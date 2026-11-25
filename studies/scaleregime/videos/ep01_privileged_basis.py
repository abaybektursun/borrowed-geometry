"""Episode 1 of SCALEREGIME: Privileged Basis — Why Neuron Axes Matter.

Run directly to synthesize narration, render 1080p30 MP4, and save the 6-frame QA contact sheet:
    python3 studies/scaleregime/videos/ep01_privileged_basis.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle
import numpy as np

# Allow execution either as module or direct script
VIDEOS_DIR = Path(__file__).resolve().parent
if str(VIDEOS_DIR) not in sys.path:
    sys.path.insert(0, str(VIDEOS_DIR))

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
    WHITE,
    Scene,
    clamp01,
    draw_card,
    draw_glow_arrow,
    draw_glow_line,
    ease,
    lerp,
    render_episode,
    subprogress,
)


EP_TAG = "EP 01"
EP_TITLE = "PRIVILEGED BASIS · Why Neuron Axes Matter"
OUT_MP4 = VIDEOS_DIR / "ep01_privileged_basis.mp4"
OUT_CONTACT = VIDEOS_DIR / "contact_ep01.png"

# Verified BPR_bulk(0.90; 16) values from RESULTS.md across 3 architecture families
BPR_BULK_DATA: list[tuple[str, float, str, str]] = [
    ("Qwen3-0.6B", 3.60, "Qwen3 Dense", CYAN),
    ("1.7B", 5.88, "Qwen3 Dense", CYAN),
    ("4B", 5.05, "Qwen3 Dense", CYAN),
    ("8B", 6.45, "Qwen3 Dense", CYAN),
    ("14B", 8.22, "Qwen3 Dense", CYAN),
    ("32B", 3.78, "Qwen3 Dense", CYAN),
    ("OLMoE", 2.15, "MoE", AMBER),
    ("30B-A3B", 1.96, "MoE", AMBER),
    ("35B-A3B", 1.78, "MoE", AMBER),
    ("Gemma4-E2B", 4.54, "Gemma 4", VIOLET),
    ("E4B", 7.15, "Gemma 4", VIOLET),
    ("31B", 2.72, "Gemma 4", VIOLET),
]


def _make_stage(fig: plt.Figure) -> plt.Axes:
    """Create normalized [0, 1]^2 drawing stage strictly inside the safe [0.13, 0.89] band."""
    ax = fig.add_axes([0.035, 0.13, 0.93, 0.76], facecolor="none")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    return ax


def _style_subaxes(ax: plt.Axes) -> None:
    """Apply consistent dark-studio grid and spine styling to a data sub-axes."""
    ax.set_facecolor(BG_PANEL)
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("bottom", "left"):
        ax.spines[spine_name].set_color(BORDER)
        ax.spines[spine_name].set_linewidth(1.1)
    ax.tick_params(colors=MUTED, labelsize=10.5)
    ax.grid(axis="y", color=GRID, lw=0.8, alpha=0.65, zorder=0)


# ---------------------------------------------------------------------------
# Scene 1 — The 90% Pruning Paradox
# ---------------------------------------------------------------------------

def render_scene_1(fig: plt.Figure, u: float, _gu: float) -> None:
    """Scene 1: 90% neuron zeroing hook + competing hypotheses."""
    stage = _make_stage(fig)

    t_in = max(0.30, subprogress(u, 0.0, 0.14))
    t_prune = subprogress(u, 0.22, 0.56)
    t_hyp_a = max(0.18, subprogress(u, 0.26, 0.50))
    t_hyp_b = max(0.18, subprogress(u, 0.44, 0.68))

    # Stage title
    stage.text(
        0.01, 0.945, "THE 90% PRUNING PARADOX",
        color=TEXT, fontsize=18.5, fontweight="bold", va="center", ha="left", alpha=t_in,
    )
    stage.text(
        0.01, 0.890, "Zeroing the smallest 90% of MLP neurons leaves next-token prediction almost unchanged.",
        color=MUTED, fontsize=11.8, va="center", ha="left", alpha=t_in,
    )

    # Left panel card
    draw_card(stage, 0.01, 0.04, 0.525, 0.80, fc=BG_PANEL, ec=BORDER, lw=1.3, alpha=0.95)
    stage.text(0.032, 0.79, "MLP Activation Vector  h", color=TEXT, fontsize=13.5, fontweight="bold", va="center")
    kept_pct = int(round(lerp(100, 10, t_prune)))
    zero_pct = 100 - kept_pct
    stage.text(
        0.515, 0.79,
        f"Kept: {kept_pct}%   ·   Zeroed: {zero_pct}%",
        color=CYAN if t_prune > 0.45 else MUTED,
        fontsize=11.2, fontweight="bold", va="center", ha="right",
    )

    # Activation impulse skyline inside dedicated data axes (strictly inside Left Panel)
    ax_vec = fig.add_axes([0.062, 0.305, 0.445, 0.375], facecolor="#0A101C")
    _style_subaxes(ax_vec)
    ax_vec.set_facecolor("#0A101C")
    ax_vec.grid(False)
    ax_vec.set_xticks([])
    ax_vec.set_yticks([-1.0, 0.0, 1.0])
    ax_vec.set_yticklabels(["-1", "0", "+1"], fontsize=9.5, color=DIM)

    rng = np.random.default_rng(7)
    n_bars = 40
    vals = rng.uniform(-0.14, 0.14, size=n_bars)
    spike_idx = {4: 0.94, 15: -0.82, 24: 0.76, 33: 0.88}  # top 10% (4 / 40)
    for idx, val in spike_idx.items():
        vals[idx] = val

    tau = 0.22
    ax_vec.axhline(0.0, color=BORDER, lw=1.0, zorder=1)
    if t_prune > 0.02:
        ax_vec.axhspan(-tau, tau, color=ROSE, alpha=0.10 * t_prune, zorder=1)
        ax_vec.axhline(tau, color=ROSE, lw=0.9, ls="--", alpha=0.55 * t_prune, zorder=2)
        ax_vec.axhline(-tau, color=ROSE, lw=0.9, ls="--", alpha=0.55 * t_prune, zorder=2)

    grow_master = subprogress(u, 0.0, 0.22)
    for idx, val in enumerate(vals):
        is_top = idx in spike_idx
        grow = clamp01((grow_master * 1.35) - (idx / n_bars) * 0.35 + 0.18)
        if is_top:
            h_cur = val * ease(grow)
            bar_color = CYAN
            alpha = 0.96
            if t_prune > 0.15:
                ax_vec.bar(idx, h_cur, width=0.84, color=CYAN, alpha=0.22 * t_prune, zorder=3)
        else:
            h_cur = val * ease(grow) * (1.0 - 0.97 * t_prune)
            bar_color = MUTED if t_prune < 0.35 else DIM
            alpha = lerp(0.75, 0.22, t_prune)
        ax_vec.bar(idx, h_cur, width=0.68, color=bar_color, alpha=alpha, zorder=4)

    if t_prune > 0.25:
        lbl_a = subprogress(t_prune, 0.25, 0.80)
        ax_vec.text(
            0.98, 0.96, "Top 10% retained", transform=ax_vec.transAxes,
            color=CYAN, fontsize=10.0, fontweight="bold", ha="right", va="top", alpha=lbl_a,
        )
        ax_vec.text(
            0.02, 0.06, r"Bottom 90% $\rightarrow$ 0", transform=ax_vec.transAxes,
            color=ROSE, fontsize=10.0, fontweight="bold", ha="left", va="bottom", alpha=lbl_a,
        )
    ax_vec.set_xlim(-0.8, n_bars - 0.2)
    ax_vec.set_ylim(-1.12, 1.24)

    # Loss gauge at bottom of left panel
    stage.text(0.035, 0.165, "Language Model Loss Impact", color=MUTED, fontsize=11.0, fontweight="bold", va="center")
    draw_card(stage, 0.035, 0.075, 0.475, 0.055, fc="#0A101C", ec=BORDER, lw=1.0, radius=0.010, zorder=3)
    loss_frac = lerp(0.04, 0.13, t_prune)
    draw_card(
        stage, 0.039, 0.081, max(0.018, 0.465 * loss_frac), 0.043,
        fc=MINT, ec="none", alpha=0.92, radius=0.005, zorder=4,
    )
    status_txt = "Intact  (baseline)" if t_prune < 0.35 else "Barely flinches  (+small ΔNLL)"
    stage.text(
        0.500, 0.102, status_txt,
        color=MINT, fontsize=10.8, fontweight="bold", va="center", ha="right", zorder=5,
    )

    # Right panel: Competing Hypotheses
    stage.text(
        0.562, 0.810, "TWO FIRST-PRINCIPLES EXPLANATIONS",
        color=MUTED, fontsize=11.5, fontweight="bold", va="center", alpha=max(0.35, t_hyp_a),
    )

    # Card A: Privileged Basis
    draw_card(stage, 0.560, 0.465, 0.430, 0.305, fc=BG_CARD, ec=CYAN, lw=1.5, alpha=0.96 * t_hyp_a)
    stage.text(0.585, 0.715, "1 · Privileged Neuron Basis", color=CYAN, fontsize=13.8, fontweight="bold",
               va="center", alpha=t_hyp_a)
    stage.text(
        0.585, 0.610,
        "Individual neuron axes e_j encode discrete\nsparse features. Rotating coordinates smears\ninformation across many directions.",
        color=TEXT, fontsize=11.0, va="center", linespacing=1.42, alpha=t_hyp_a,
    )
    ix0, iy0 = 0.905, 0.545
    draw_glow_line(stage, [ix0 - 0.045, ix0 + 0.055], [iy0, iy0], DIM, lw=1.2, alpha=0.8 * t_hyp_a)
    draw_glow_line(stage, [ix0, ix0], [iy0 - 0.045, iy0 + 0.095], DIM, lw=1.2, alpha=0.8 * t_hyp_a)
    draw_glow_arrow(stage, ix0, iy0, ix0 + 0.052, iy0 + 0.010, CYAN, lw=2.3, alpha=t_hyp_a)

    # VS divider
    stage.text(0.775, 0.422, "VS", color=DIM, fontsize=11.5, fontweight="bold", va="center", ha="center", alpha=t_hyp_b)

    # Card B: Heavy-Tailed Geometry
    draw_card(stage, 0.560, 0.075, 0.430, 0.305, fc=BG_CARD, ec=AMBER, lw=1.5, alpha=0.96 * t_hyp_b)
    stage.text(0.585, 0.325, "2 · Heavy-Tailed Norm Concentration", color=AMBER, fontsize=13.8, fontweight="bold",
               va="center", alpha=t_hyp_b)
    stage.text(
        0.585, 0.220,
        "Any heavy-tailed vector concentrates most of\nits L2 norm in the largest 10% of entries.\nAxes themselves could be arbitrary.",
        color=TEXT, fontsize=11.0, va="center", linespacing=1.42, alpha=t_hyp_b,
    )
    jx0, jy0 = 0.905, 0.155
    th = math.radians(38)
    for ang in (th, th + math.pi / 2):
        dx, dy = 0.052 * math.cos(ang), 0.052 * math.sin(ang) * 1.4
        draw_glow_line(stage, [jx0 - dx, jx0 + dx], [jy0 - dy, jy0 + dy], AMBER, lw=1.4, alpha=0.85 * t_hyp_b)
    draw_glow_arrow(stage, jx0, jy0, jx0 + 0.042, jy0 + 0.045, TEXT, lw=2.1, alpha=t_hyp_b)


# ---------------------------------------------------------------------------
# Scene 2 — Inside a SwiGLU MLP + 48-Neuron Spectrum
# ---------------------------------------------------------------------------

def render_scene_2(fig: plt.Figure, u: float, _gu: float) -> None:
    """Scene 2: SwiGLU dataflow diagram + 48 sorted neurons where bottom 90% collapse."""
    stage = _make_stage(fig)

    t_flow = max(0.35, subprogress(u, 0.0, 0.22))
    t_bars = subprogress(u, 0.04, 0.38)
    t_cut = subprogress(u, 0.34, 0.50)
    t_mask = subprogress(u, 0.46, 0.82)

    # Top title
    stage.text(
        0.01, 0.955, "INSIDE A SwiGLU MLP BLOCK",
        color=TEXT, fontsize=17.5, fontweight="bold", va="center", alpha=t_flow,
    )
    stage.text(
        0.99, 0.955,
        r"$x \;\rightarrow\; h = \mathrm{act}(W_{\mathrm{gate}} x) \odot (W_{\mathrm{up}} x) \;\rightarrow\; \Delta x = W_{\mathrm{down}} h$",
        color=CYAN, fontsize=12.6, va="center", ha="right", alpha=t_flow,
    )

    # Architecture Flow Box (top band of stage: y in [0.545, 0.890])
    draw_card(stage, 0.01, 0.545, 0.98, 0.345, fc=BG_PANEL, ec=BORDER, lw=1.2, alpha=0.95)

    draw_card(stage, 0.035, 0.660, 0.105, 0.115, fc=BG_CARD, ec=MUTED, lw=1.4, alpha=t_flow, zorder=4)
    stage.text(0.0875, 0.718, "$x$\nInput", color=TEXT, fontsize=12.0, fontweight="bold",
               va="center", ha="center", alpha=t_flow, zorder=5)

    draw_glow_arrow(stage, 0.142, 0.742, 0.215, 0.805, VIOLET, lw=2.2, alpha=t_flow)
    draw_card(stage, 0.218, 0.755, 0.175, 0.100, fc=BG_CARD, ec=VIOLET, lw=1.4, alpha=t_flow, zorder=4)
    stage.text(0.3055, 0.805, r"$\mathrm{act}(W_{\mathrm{gate}} x)$", color=VIOLET, fontsize=12.2,
               fontweight="bold", va="center", ha="center", alpha=t_flow, zorder=5)

    draw_glow_arrow(stage, 0.142, 0.692, 0.215, 0.625, CYAN, lw=2.2, alpha=t_flow)
    draw_card(stage, 0.218, 0.575, 0.175, 0.100, fc=BG_CARD, ec=CYAN, lw=1.4, alpha=t_flow, zorder=4)
    stage.text(0.3055, 0.625, r"$W_{\mathrm{up}} x$", color=CYAN, fontsize=12.2,
               fontweight="bold", va="center", ha="center", alpha=t_flow, zorder=5)

    draw_glow_arrow(stage, 0.395, 0.805, 0.455, 0.740, VIOLET, lw=2.2, alpha=t_flow)
    draw_glow_arrow(stage, 0.395, 0.625, 0.455, 0.695, CYAN, lw=2.2, alpha=t_flow)
    draw_card(stage, 0.456, 0.672, 0.056, 0.090, fc="#192338", ec=TEXT, lw=1.4, alpha=t_flow, radius=0.025, zorder=4)
    stage.text(0.484, 0.717, r"$\odot$", color=WHITE, fontsize=16.5, fontweight="bold",
               va="center", ha="center", alpha=t_flow, zorder=5)

    draw_glow_arrow(stage, 0.514, 0.718, 0.566, 0.718, CYAN, lw=2.5, alpha=t_flow)
    draw_card(stage, 0.568, 0.642, 0.125, 0.150, fc="#0D2235", ec=CYAN, lw=2.0, alpha=t_flow, zorder=4)
    stage.text(0.6305, 0.735, "$h$", color=CYAN, fontsize=16.0, fontweight="bold",
               va="center", ha="center", alpha=t_flow, zorder=5)
    stage.text(0.6305, 0.675, "Neuron Basis", color=TEXT, fontsize=10.2,
               va="center", ha="center", alpha=t_flow, zorder=5)

    draw_glow_arrow(stage, 0.695, 0.718, 0.745, 0.718, MINT, lw=2.2, alpha=t_flow)
    draw_card(stage, 0.747, 0.660, 0.095, 0.115, fc=BG_CARD, ec=MINT, lw=1.4, alpha=t_flow, zorder=4)
    stage.text(0.7945, 0.718, r"$W_{\mathrm{down}}$", color=MINT, fontsize=12.5, fontweight="bold",
               va="center", ha="center", alpha=t_flow, zorder=5)

    draw_glow_arrow(stage, 0.844, 0.718, 0.885, 0.718, MINT, lw=2.2, alpha=t_flow)
    draw_card(stage, 0.887, 0.660, 0.088, 0.115, fc=BG_CARD, ec=MINT, lw=1.5, alpha=t_flow, zorder=4)
    stage.text(0.931, 0.718, r"$\Delta x$", color=MINT, fontsize=13.8, fontweight="bold",
               va="center", ha="center", alpha=t_flow, zorder=5)

    # Animated signal pulse traveling along flow
    if 0.04 < u < 0.48:
        pulse_u = subprogress(u, 0.04, 0.44)
        px = lerp(0.09, 0.93, pulse_u)
        if 0.14 < px < 0.46:
            frac = clamp01((px - 0.14) / 0.32)
            py_top = 0.718 + 0.087 * math.sin(frac * math.pi)
            py_bot = 0.718 - 0.087 * math.sin(frac * math.pi)
            stage.scatter([px, px], [py_top, py_bot], s=95, color=[VIOLET, CYAN], alpha=0.85, zorder=8)
        else:
            stage.scatter([px], [0.718], s=110, color=CYAN if px < 0.72 else MINT, alpha=0.90, zorder=8)

    # Bottom Half: 48-Neuron Sorted Magnitude Spectrum
    ax_spec = fig.add_axes([0.070, 0.185, 0.865, 0.305], facecolor=BG_PANEL)
    _style_subaxes(ax_spec)

    n_neurons = 48
    k_keep = 5  # top 10% of 48 neurons
    ranks = np.arange(1, n_neurons + 1)
    mags = 1.0 * (ranks.astype(float) ** -0.82)
    mags = mags / mags[0]

    for idx, mag in enumerate(mags):
        r = idx + 1
        grow = clamp01(t_bars * 1.45 - (idx / n_neurons) * 0.45 + 0.10)
        base_h = mag * ease(grow)
        is_top = r <= k_keep

        if is_top:
            if t_mask > 0.04:
                ax_spec.bar(r, base_h, width=0.92, color=CYAN, alpha=0.22 * t_mask, zorder=3)
                ax_spec.bar(r, base_h, width=0.82, color=CYAN, alpha=0.35 * t_mask, zorder=4)
            ax_spec.bar(r, base_h, width=0.68, color=CYAN, alpha=lerp(0.85, 1.0, t_mask), zorder=5)
        else:
            if t_mask > 0.02:
                ax_spec.bar(
                    r, base_h, width=0.68, facecolor="none", edgecolor=DIM,
                    lw=0.7, alpha=0.28 * t_mask, zorder=2,
                )
            h_cur = base_h * (1.0 - t_mask)
            col = MUTED if t_mask < 0.3 else ROSE
            ax_spec.bar(r, h_cur, width=0.68, color=col, alpha=lerp(0.75, 0.18, t_mask), zorder=4)

    if t_cut > 0.01:
        cut_x = k_keep + 0.5
        ax_spec.axvline(cut_x, color=CYAN, lw=1.7, ls="--", alpha=0.85 * t_cut, zorder=6)
        ax_spec.axvspan(cut_x, n_neurons + 0.7, color=ROSE, alpha=0.05 * t_cut, zorder=1)
        ax_spec.text(
            cut_x + 0.7, 0.90,
            f"Top 10% kept ({k_keep}/48)",
            color=CYAN, fontsize=11.0, fontweight="bold", va="top", ha="left", alpha=t_cut,
        )
        ax_spec.text(
            n_neurons - 0.5, 0.88,
            f"Bottom 90% ({n_neurons - k_keep}/48) " + r"$\rightarrow$ collapsed to 0",
            color=ROSE if t_mask > 0.3 else MUTED, fontsize=11.0, fontweight="bold",
            va="top", ha="right", alpha=t_cut,
        )

    ax_spec.set_xlim(0.2, n_neurons + 0.8)
    ax_spec.set_ylim(0.0, 1.08)
    ax_spec.set_xticks([1, 5, 12, 24, 36, 48])
    ax_spec.set_yticks([0.0, 0.5, 1.0])
    ax_spec.set_ylabel(r"Normalized $|h_j|$", color=MUTED, fontsize=11.0)
    ax_spec.set_xlabel("48 MLP Neurons Sorted Descending by Magnitude $|h_j|$", color=MUTED, fontsize=10.8)


# ---------------------------------------------------------------------------
# Scene 3 — The Orthogonal Rotation Test (Q^T Q = I)
# ---------------------------------------------------------------------------

def render_scene_3(fig: plt.Figure, u: float, _gu: float) -> None:
    """Scene 3: 2D geometric vector-space frame rotation + Basis Privilege Ratio."""
    stage = _make_stage(fig)

    t_nat = max(0.35, subprogress(u, 0.0, 0.18))
    t_nat_prune = subprogress(u, 0.16, 0.36)
    t_rot_frame = subprogress(u, 0.34, 0.60)
    t_rot_prune = subprogress(u, 0.58, 0.84)
    t_formula = max(0.45, subprogress(u, 0.62, 0.88))

    # Left: Exact 1:1 physical square 2D vector space
    ax_vec = fig.add_axes([0.060, 0.165, 0.395, 0.702], facecolor=BG_PANEL)
    ax_vec.set_aspect("equal")
    ax_vec.set_xlim(-1.28, 1.28)
    ax_vec.set_ylim(-1.28, 1.28)
    for spine in ax_vec.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(1.2)
    ax_vec.set_xticks([-1.0, 0.0, 1.0])
    ax_vec.set_yticks([-1.0, 0.0, 1.0])
    ax_vec.tick_params(colors=DIM, labelsize=9.5)

    unit_circle = Circle((0.0, 0.0), 1.0, fill=False, edgecolor=MINT, lw=1.1, ls=":", alpha=0.45, zorder=1)
    ax_vec.add_patch(unit_circle)
    ax_vec.text(-1.18, 1.15, "2D Activation Space  (||h|| = 1)", color=MUTED, fontsize=10.5, fontweight="bold")

    ax_vec.axhline(0.0, color=GRID, lw=1.0, zorder=1)
    ax_vec.axvline(0.0, color=GRID, lw=1.0, zorder=1)
    draw_glow_arrow(ax_vec, 0.0, 0.0, 1.12, 0.0, CYAN, lw=1.8, head_scale=13.0, alpha=0.60, zorder=2)
    draw_glow_arrow(ax_vec, 0.0, 0.0, 0.0, 1.12, CYAN, lw=1.8, head_scale=13.0, alpha=0.60, zorder=2)
    ax_vec.text(1.15, -0.11, r"$e_1$", color=CYAN, fontsize=12.0, fontweight="bold")
    ax_vec.text(-0.14, 1.14, r"$e_2$", color=CYAN, fontsize=12.0, fontweight="bold")

    hx, hy = 0.985, 0.172
    draw_glow_arrow(ax_vec, 0.0, 0.0, hx * t_nat, hy * t_nat, WHITE, lw=3.0, head_scale=17.0, alpha=0.98, zorder=7)
    if t_nat > 0.4:
        ax_vec.text(0.56, 0.16, r"$h$", color=WHITE, fontsize=13.5, fontweight="bold",
                    ha="center", va="bottom", alpha=t_nat, zorder=8)

    if t_nat_prune > 0.01:
        cur_y = lerp(hy, 0.0, t_nat_prune)
        ax_vec.plot([hx, hx], [hy, cur_y], color=MINT, lw=1.8, ls="--", alpha=0.85 * t_nat_prune, zorder=5)
        draw_glow_arrow(
            ax_vec, 0.0, 0.0, hx, cur_y, MINT, lw=2.3, head_scale=14.0,
            alpha=0.92 * t_nat_prune, zorder=6,
        )
        if t_nat_prune > 0.5:
            ax_vec.text(
                0.76, -0.22,
                r"$\hat{h}_{\mathrm{nat}}$ (tiny error)",
                color=MINT, fontsize=9.8, fontweight="bold", ha="center",
                alpha=subprogress(t_nat_prune, 0.5, 1.0), zorder=8,
            )

    theta_target = math.radians(42.0)
    if t_rot_frame > 0.01:
        theta = theta_target * t_rot_frame
        q1 = np.array([math.cos(theta), math.sin(theta)])
        q2 = np.array([-math.sin(theta), math.cos(theta)])

        for offset in (-0.6, 0.0, 0.6):
            p0 = offset * q2 - 1.2 * q1
            p1 = offset * q2 + 1.2 * q1
            ax_vec.plot([p0[0], p1[0]], [p0[1], p1[1]], color=AMBER, lw=0.7, alpha=0.18 * t_rot_frame, zorder=1)
            r0 = offset * q1 - 1.2 * q2
            r1 = offset * q1 + 1.2 * q2
            ax_vec.plot([r0[0], r1[0]], [r0[1], r1[1]], color=AMBER, lw=0.7, alpha=0.18 * t_rot_frame, zorder=1)

        draw_glow_arrow(ax_vec, 0.0, 0.0, 1.10 * q1[0], 1.10 * q1[1], AMBER, lw=2.0, head_scale=13.5, alpha=0.88, zorder=4)
        draw_glow_arrow(ax_vec, 0.0, 0.0, 1.10 * q2[0], 1.10 * q2[1], AMBER, lw=2.0, head_scale=13.5, alpha=0.88, zorder=4)
        ax_vec.text(1.13 * q1[0], 1.13 * q1[1] + 0.05, r"$q_1$", color=AMBER, fontsize=11.8, fontweight="bold", zorder=8)
        ax_vec.text(1.13 * q2[0] - 0.09, 1.13 * q2[1], r"$q_2$", color=AMBER, fontsize=11.8, fontweight="bold", zorder=8)

        arc = Arc((0, 0), 0.56, 0.56, angle=0.0, theta1=0.0, theta2=math.degrees(theta),
                  color=AMBER, lw=1.6, alpha=0.80, zorder=3)
        ax_vec.add_patch(arc)
        ax_vec.text(0.32, 0.11, r"$Q$", color=AMBER, fontsize=11.0, fontweight="bold")

        if t_rot_prune > 0.01:
            h_vec = np.array([hx, hy])
            c1 = float(np.dot(h_vec, q1))
            proj = c1 * q1
            cur_end = (1.0 - t_rot_prune) * h_vec + t_rot_prune * proj

            ax_vec.plot(
                [h_vec[0], cur_end[0]], [h_vec[1], cur_end[1]],
                color=ROSE, lw=2.4, ls="-", alpha=0.95 * t_rot_prune, zorder=7,
            )
            draw_glow_arrow(
                ax_vec, 0.0, 0.0, cur_end[0], cur_end[1],
                AMBER, lw=2.6, head_scale=15.0, alpha=0.95 * t_rot_prune, zorder=6,
            )
            if t_rot_prune > 0.5:
                mid = 0.5 * (h_vec + proj)
                ax_vec.text(
                    mid[0] + 0.05, mid[1] + 0.04,
                    "Large error!",
                    color=ROSE, fontsize=10.2, fontweight="bold", ha="left", va="bottom",
                    alpha=subprogress(t_rot_prune, 0.5, 1.0), zorder=9,
                )
                ax_vec.text(
                    proj[0] - 0.14, proj[1] + 0.06,
                    r"$\hat{h}_{\mathrm{rot}}$",
                    color=AMBER, fontsize=11.5, fontweight="bold", ha="right", va="center",
                    alpha=subprogress(t_rot_prune, 0.5, 1.0), zorder=9,
                )

    # Right Side Cards (stage x in [0.47, 0.99])
    draw_card(stage, 0.47, 0.675, 0.52, 0.270, fc=BG_CARD, ec=AMBER, lw=1.4, alpha=0.96)
    stage.text(0.495, 0.895, "EXACT ORTHOGONAL ROTATION", color=AMBER, fontsize=12.5, fontweight="bold", va="center")
    stage.text(
        0.495, 0.815,
        r"$Q^T Q = I$   ·   2-pass permuted signed DCT",
        color=TEXT, fontsize=12.0, fontweight="bold", va="center",
    )
    stage.text(
        0.495, 0.730,
        r"Norm-preserving: $\|Q h\|_2 = \|h\|_2$  (variance & geometry intact)",
        color=MUTED, fontsize=10.6, va="center",
    )

    # Card 2: Error Comparison Bars
    draw_card(stage, 0.47, 0.365, 0.52, 0.275, fc=BG_CARD, ec=BORDER, lw=1.3, alpha=0.96)
    stage.text(
        0.495, 0.595,
        r"PRUNING DISTORTION  (Smaller Coord $\rightarrow$ 0)",
        color=TEXT, fontsize=11.8, fontweight="bold", va="center",
    )

    nat_err = 0.172
    rot_err = 0.533
    max_bar_w = 0.305

    stage.text(0.495, 0.505, "Native basis", color=MINT, fontsize=11.0, fontweight="bold", va="center")
    draw_card(stage, 0.630, 0.483, max_bar_w, 0.044, fc="#0A101C", ec=BORDER, lw=0.8, radius=0.008, zorder=3)
    w_nat = max_bar_w * (nat_err / 0.65) * t_nat_prune
    if w_nat > 0.008:
        draw_card(stage, 0.630, 0.483, w_nat, 0.044, fc=MINT, ec="none", alpha=0.92, radius=0.005, zorder=4)
    if t_nat_prune > 0.35:
        stage.text(0.630 + w_nat + 0.012, 0.505, f"{nat_err:.2f}", color=MINT, fontsize=10.8,
                   fontweight="bold", va="center", alpha=t_nat_prune, zorder=5)

    stage.text(0.495, 0.422, "Rotated basis", color=ROSE, fontsize=11.0, fontweight="bold", va="center")
    draw_card(stage, 0.630, 0.400, max_bar_w, 0.044, fc="#0A101C", ec=BORDER, lw=0.8, radius=0.008, zorder=3)
    w_rot = max_bar_w * (rot_err / 0.65) * t_rot_prune
    if w_rot > 0.008:
        draw_card(stage, 0.630, 0.400, w_rot, 0.044, fc=ROSE, ec="none", alpha=0.92, radius=0.005, zorder=4)
    if t_rot_prune > 0.35:
        stage.text(0.630 + w_rot + 0.012, 0.422, f"{rot_err:.2f}  (3.1×)", color=ROSE, fontsize=10.8,
                   fontweight="bold", va="center", alpha=t_rot_prune, zorder=5)

    # Card 3: Basis Privilege Ratio Formula
    draw_card(stage, 0.47, 0.045, 0.52, 0.285, fc="#0D192B", ec=CYAN, lw=1.6, alpha=0.97 * t_formula)
    stage.text(0.495, 0.282, "BASIS PRIVILEGE RATIO", color=CYAN, fontsize=12.2, fontweight="bold", va="center")
    stage.text(
        0.730, 0.175,
        r"$\mathrm{BPR}(p) \;=\; \frac{\Delta \mathrm{NLL}_{\mathrm{rot}}(p)}{\Delta \mathrm{NLL}_{\mathrm{nat}}(p)}$",
        color=WHITE, fontsize=17.5, fontweight="bold", va="center", ha="center",
    )
    stage.text(
        0.730, 0.080,
        "BPR = 1.0: Basis-Invariant     |     BPR > 1.0: Privileged Neuron Axes",
        color=MUTED, fontsize=10.2, fontweight="bold", va="center", ha="center",
    )


# ---------------------------------------------------------------------------
# Scene 4 — Ruling Out Massive-Activation Outliers
# ---------------------------------------------------------------------------

def render_scene_4(fig: plt.Figure, u: float, _gu: float) -> None:
    """Scene 4: Top-16 static outlier sink neurons locked untouched & unrotated in both arms."""
    stage = _make_stage(fig)

    t_title = max(0.45, subprogress(u, 0.0, 0.12))
    t_bars = subprogress(u, 0.02, 0.28)
    t_lock = subprogress(u, 0.24, 0.50)
    t_arms = subprogress(u, 0.46, 0.80)

    stage.text(
        0.01, 0.955, "RULING OUT MASSIVE-ACTIVATION OUTLIERS",
        color=TEXT, fontsize=17.5, fontweight="bold", va="center", alpha=t_title,
    )
    stage.text(
        0.99, 0.955,
        "Locking top-16 sink neurons isolates the remaining d - 16 bulk coordinates.",
        color=MUTED, fontsize=11.0, va="center", ha="right", alpha=t_title,
    )

    ax_out = fig.add_axes([0.075, 0.455, 0.875, 0.365], facecolor=BG_PANEL)
    _style_subaxes(ax_out)

    n_total = 56
    n_out = 16
    heights = np.empty(n_total, dtype=float)
    heights[:n_out] = 0.96 * (np.linspace(1.0, 0.72, n_out) ** 1.15)
    heights[n_out:] = 0.24 * (np.linspace(1.0, 0.18, n_total - n_out) ** 1.25)

    for i, h_val in enumerate(heights):
        r = i + 1
        grow = clamp01(t_bars * 1.35 - (i / n_total) * 0.35 + 0.15)
        cur_h = h_val * ease(grow)
        if r <= n_out:
            col = AMBER if t_lock < 0.35 else MINT
            ax_out.bar(r, cur_h, width=0.68, color=col, alpha=0.92, zorder=4)
        else:
            is_bulk_top = (r - n_out) <= 4
            if t_arms > 0.2 and not is_bulk_top:
                ax_out.bar(r, cur_h, width=0.68, facecolor="none", edgecolor=DIM, lw=0.6, alpha=0.35 * t_arms, zorder=2)
                cur_h_draw = cur_h * (1.0 - 0.85 * subprogress(t_arms, 0.2, 0.95))
                ax_out.bar(r, cur_h_draw, width=0.68, color=CYAN, alpha=0.35, zorder=3)
            else:
                ax_out.bar(r, cur_h, width=0.68, color=CYAN, alpha=0.88, zorder=4)

    if t_lock > 0.02:
        ax_out.axvspan(0.4, n_out + 0.55, color=MINT, alpha=0.09 * t_lock, zorder=1)
        ax_out.axvline(n_out + 0.55, color=MINT, lw=1.8, ls="--", alpha=0.90 * t_lock, zorder=6)
        ax_out.text(
            (n_out + 1) / 2.0, 1.03,
            "TOP-16 STATIC OUTLIERS\nLOCKED & UNROTATED",
            color=MINT, fontsize=10.0, fontweight="bold", ha="center", va="bottom",
            alpha=t_lock,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0B1F1B", edgecolor=MINT, lw=1.1),
        )

    if t_arms > 0.05:
        ax_out.axvspan(n_out + 0.55, n_total + 0.6, color=CYAN, alpha=0.04 * t_arms, zorder=1)
        ax_out.text(
            (n_out + 1 + n_total) / 2.0, 0.84,
            r"Remaining Bulk ($d - 16$ coordinates)  $\rightarrow$  tested by $Q_{\mathrm{bulk}}$ & 90% masking",
            color=CYAN, fontsize=11.0, fontweight="bold", ha="center", va="center", alpha=t_arms,
        )

    ax_out.set_xlim(0.2, n_total + 0.8)
    ax_out.set_ylim(0.0, 1.24)
    ax_out.set_xticks([1, 8, 16, 28, 42, 56])
    ax_out.set_yticks([0.0, 0.5, 1.0])
    ax_out.set_ylabel(r"Corpus Energy $\mathbb{E}[h_j^2]$", color=MUTED, fontsize=10.8)
    ax_out.set_xlabel("Neurons Sorted by Static Mean Energy (Top-16 Outliers vs. Bulk)", color=MUTED, fontsize=10.5)

    # Bottom Twin Comparison Cards
    card_alpha = 0.96 * max(0.35, t_arms)
    draw_card(stage, 0.01, 0.035, 0.465, 0.305, fc=BG_CARD, ec=CYAN, lw=1.4, alpha=card_alpha)
    stage.text(0.032, 0.295, "ARM 1 · NATIVE BULK", color=CYAN, fontsize=12.5, fontweight="bold", va="center")
    draw_card(stage, 0.032, 0.165, 0.140, 0.085, fc="#0B221D", ec=MINT, lw=1.2, radius=0.010, zorder=4)
    stage.text(0.102, 0.207, "Top-16\nLocked", color=MINT, fontsize=10.0, fontweight="bold", va="center", ha="center", zorder=5)
    stage.text(0.188, 0.207, "+", color=MUTED, fontsize=14.0, fontweight="bold", va="center", ha="center")
    draw_card(stage, 0.205, 0.165, 0.245, 0.085, fc="#0B1928", ec=CYAN, lw=1.2, radius=0.010, zorder=4)
    stage.text(0.327, 0.207, "Native Bulk (d-16)\nZero bottom 90%", color=TEXT, fontsize=10.0, fontweight="bold", va="center", ha="center", zorder=5)
    stage.text(0.032, 0.082, r"Measures baseline sparse loss  $\Delta\mathrm{NLL}_{\mathrm{nat,bulk}}$", color=MUTED, fontsize=10.5, va="center")

    draw_card(stage, 0.525, 0.035, 0.465, 0.305, fc=BG_CARD, ec=AMBER, lw=1.4, alpha=card_alpha)
    stage.text(0.547, 0.295, "ARM 2 · ROTATED BULK", color=AMBER, fontsize=12.5, fontweight="bold", va="center")
    draw_card(stage, 0.547, 0.165, 0.140, 0.085, fc="#0B221D", ec=MINT, lw=1.2, radius=0.010, zorder=4)
    stage.text(0.617, 0.207, "Top-16\nLocked", color=MINT, fontsize=10.0, fontweight="bold", va="center", ha="center", zorder=5)
    stage.text(0.703, 0.207, "+", color=MUTED, fontsize=14.0, fontweight="bold", va="center", ha="center")
    draw_card(stage, 0.720, 0.165, 0.245, 0.085, fc="#23190B", ec=AMBER, lw=1.2, radius=0.010, zorder=4)
    stage.text(0.842, 0.207, r"$Q_{\mathrm{bulk}}$ on (d-16)" + "\nZero bottom 90%", color=TEXT, fontsize=10.0, fontweight="bold", va="center", ha="center", zorder=5)
    stage.text(0.547, 0.082, r"$\mathrm{BPR}_{\mathrm{bulk}}(0.90; 16) = \Delta\mathrm{NLL}_{\mathrm{rot,bulk}} / \Delta\mathrm{NLL}_{\mathrm{nat,bulk}}$",
               color=AMBER, fontsize=10.8, fontweight="bold", va="center")


# ---------------------------------------------------------------------------
# Scene 5 — Real Data Across 15 Models & 3 Families
# ---------------------------------------------------------------------------

def render_scene_5(fig: plt.Figure, u: float, _gu: float) -> None:
    """Scene 5: Verified BPR_bulk(0.90; 16) bars + 12/12 linear probe win callout."""
    stage = _make_stage(fig)

    t_title = max(0.50, subprogress(u, 0.0, 0.14))
    t_bars = subprogress(u, 0.03, 0.56)
    t_cards = max(0.35, subprogress(u, 0.35, 0.76))

    stage.text(
        0.01, 0.960, "EMPIRICAL EVIDENCE · 15 MODELS & 3 FAMILIES",
        color=TEXT, fontsize=17.2, fontweight="bold", va="center", alpha=t_title,
    )
    stage.text(
        0.01, 0.912,
        r"Outlier-protected $\mathrm{BPR}_{\mathrm{bulk}}(0.90; 16)$ clears $1.0\times$ everywhere — native neuron axes are genuinely privileged.",
        color=MUTED, fontsize=11.0, va="center", alpha=t_title,
    )

    # Bar Chart Sub-Axes (clean 0.032 gap below subtitle at fig y=0.823)
    ax_bar = fig.add_axes([0.075, 0.215, 0.605, 0.575], facecolor=BG_PANEL)
    _style_subaxes(ax_bar)

    names = [d[0] for d in BPR_BULK_DATA]
    vals = [d[1] for d in BPR_BULK_DATA]
    cols = [d[3] for d in BPR_BULK_DATA]
    n_models = len(BPR_BULK_DATA)
    x_idx = np.arange(n_models)

    ax_bar.axvspan(-0.55, 5.5, color=CYAN, alpha=0.04, zorder=0)
    ax_bar.axvspan(5.5, 8.5, color=AMBER, alpha=0.04, zorder=0)
    ax_bar.axvspan(8.5, 11.55, color=VIOLET, alpha=0.04, zorder=0)

    ax_bar.axhline(1.0, color=ROSE, lw=1.8, ls="--", alpha=0.92, zorder=5)
    # Place baseline legend pill cleanly centered in open sky above low MoE bars
    ax_bar.text(
        7.0, 7.95, "--  1.0× Basis-Invariant",
        color=ROSE, fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=6,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#1A1019", edgecolor=ROSE, lw=0.95, alpha=0.92),
    )

    for i, (val, col) in enumerate(zip(vals, cols)):
        local_t = clamp01((t_bars * 1.40) - (i / n_models) * 0.40 + 0.08)
        h_cur = val * ease(local_t)
        ax_bar.bar(i, h_cur, width=0.66, color=col, alpha=0.90, zorder=4)
        if local_t > 0.50:
            lbl_alpha = subprogress(local_t, 0.50, 1.0)
            ax_bar.text(
                i, h_cur + 0.16, f"{val:.2f}",
                color=TEXT, fontsize=9.5, fontweight="bold", ha="center", va="bottom",
                alpha=lbl_alpha, zorder=6,
            )

    ax_bar.text(2.5, 9.25, "Qwen3 Dense", color=CYAN, fontsize=10.8, fontweight="bold", ha="center")
    ax_bar.text(7.0, 9.25, "MoE", color=AMBER, fontsize=10.8, fontweight="bold", ha="center")
    ax_bar.text(10.0, 9.25, "Gemma 4", color=VIOLET, fontsize=10.8, fontweight="bold", ha="center")

    ax_bar.set_xlim(-0.6, n_models - 0.4)
    ax_bar.set_ylim(0.0, 9.95)
    ax_bar.set_xticks(x_idx)
    ax_bar.set_xticklabels(names, rotation=32, ha="right", fontsize=9.8, color=TEXT)
    ax_bar.set_yticks([0, 1, 2, 4, 6, 8])
    ax_bar.set_yticklabels(["0", "1.0×", "2", "4", "6", "8"])
    ytick_labels = ax_bar.get_yticklabels()
    ytick_labels[1].set_color(ROSE)
    ytick_labels[1].set_fontweight("bold")
    ax_bar.set_ylabel(r"$\mathrm{BPR}_{\mathrm{bulk}}(0.90; 16)$  (higher = more privileged)", color=MUTED, fontsize=10.5)

    # Right Callout Stack (stage x in [0.715, 0.99])
    draw_card(stage, 0.715, 0.615, 0.275, 0.255, fc="#0B201B", ec=MINT, lw=1.5, alpha=0.96 * t_cards)
    stage.text(0.735, 0.822, "PRIVILEGE CONFIRMED", color=MINT, fontsize=12.0, fontweight="bold", va="center")
    stage.text(
        0.735, 0.715,
        "Qwen3 peak: 8.22× (14B)\nGemma 4 peak: 7.15× (E4B)\nMoE range: 1.78× – 2.15×",
        color=TEXT, fontsize=10.2, va="center", linespacing=1.48,
    )

    draw_card(stage, 0.715, 0.230, 0.275, 0.350, fc="#0D192B", ec=CYAN, lw=1.6, alpha=0.96 * t_cards)
    stage.text(0.735, 0.534, "LINEAR PROBE CONTROL", color=CYAN, fontsize=11.4, fontweight="bold", va="center")
    stage.text(0.735, 0.448, "12 / 12", color=WHITE, fontsize=25.0, fontweight="bold", va="center")
    stage.text(0.870, 0.448, "Models\nWon", color=CYAN, fontsize=10.8, fontweight="bold", va="center", linespacing=1.2)
    stage.text(
        0.735, 0.340,
        "+0.047 to +0.093 ΔAUROC",
        color=MINT, fontsize=11.4, fontweight="bold", va="center",
    )
    stage.text(
        0.735, 0.276,
        "Top-16 native vs. rotated neurons\n(Qwen3 & OLMoE; +0.007–0.085 Gemma 4)",
        color=MUTED, fontsize=9.1, va="center", linespacing=1.35,
    )

    draw_card(stage, 0.715, 0.040, 0.275, 0.158, fc=BG_CARD, ec=AMBER, lw=1.2, alpha=0.95 * t_cards)
    stage.text(0.735, 0.145, "NEXT QUESTION", color=AMBER, fontsize=10.5, fontweight="bold", va="center")
    stage.text(
        0.735, 0.082,
        "Why do MoEs drop to 1.78–2.15×\nyet lose far less under 90% pruning?",
        color=TEXT, fontsize=9.8, va="center", linespacing=1.35,
    )


# ---------------------------------------------------------------------------
# Episode Assembly
# ---------------------------------------------------------------------------

SCENES: list[Scene] = [
    Scene(
        name="The 90% Paradox",
        narration=(
            "Zero out ninety percent of an MLP's neurons, and prediction barely flinches. "
            "Do neuron axes encode real features, or just heavy-tailed norms?"
        ),
        caption="Zeroing the smallest 90% of MLP neurons barely moves loss — why?",
        render_fn=render_scene_1,
        pad_after=0.65,
        min_duration=8.0,
    ),
    Scene(
        name="SwiGLU Spectrum",
        narration=(
            "Inside a SwiGLU block, gated and up projections form hidden vector h. "
            "Sorted by magnitude, the bottom ninety percent collapse while the top ten percent glow."
        ),
        caption="SwiGLU hidden vector h sorted by |h_j|: bottom 90% masked, top 10% retained",
        render_fn=render_scene_2,
        pad_after=0.65,
        min_duration=8.5,
    ),
    Scene(
        name="Orthogonal Rotation",
        narration=(
            "Rotate the frame by an exact orthogonal matrix Q, a norm-preserving signed DCT. "
            "Zeroing the smaller coordinate barely shifts the native vector, "
            "yet snaps rotated axes far off target, giving the Basis Privilege Ratio."
        ),
        caption="Exact orthogonal Q preserves norm, yet pruning in rotated axes distorts direction",
        render_fn=render_scene_3,
        pad_after=0.65,
        min_duration=9.0,
    ),
    Scene(
        name="Massive Outliers",
        narration=(
            "Transformers also harbor roughly sixteen massive outlier neurons that dominate norms. "
            "Locking those top sixteen untouched and unrotated in both arms isolates BPR-bulk on the remaining bulk."
        ),
        caption="Locking top-16 static outlier neurons untouched isolates bulk BPR_bulk(0.90; 16)",
        render_fn=render_scene_4,
        pad_after=0.65,
        min_duration=8.5,
    ),
    Scene(
        name="15 Models · 3 Families",
        narration=(
            "Across fifteen models and three families, BPR-bulk beats one-x everywhere, "
            "peaking at eight-point-two on Qwen3-14B and seven-point-two on Gemma 4 E4B. "
            "Native top neurons also win twelve of twelve linear probes."
        ),
        caption="BPR_bulk(0.90; 16) > 1.0× across 3 families; native top-16 neurons win 12/12 linear probes",
        render_fn=render_scene_5,
        pad_after=0.75,
        min_duration=9.0,
    ),
]


def main() -> None:
    info = render_episode(
        out_mp4=OUT_MP4,
        ep_tag=EP_TAG,
        ep_title=EP_TITLE,
        scenes=SCENES,
        contact_sheet_png=OUT_CONTACT,
    )
    print(f"Rendered {info}")


if __name__ == "__main__":
    main()
