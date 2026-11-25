"""Episode 4 of the SCALEREGIME first-principles video series.

EP 04 · DIRECTION VS. LENGTH — Angular Distortion & Post-FFN Norm Invariance.
Renders 1080p H.264/AAC MP4 + 6-frame QA contact sheet via `engine.py`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Wedge
import numpy as np

VIDEOS_DIR = Path(__file__).resolve().parent
if str(VIDEOS_DIR) not in sys.path:
    sys.path.insert(0, str(VIDEOS_DIR))

from engine import (  # noqa: E402
    AMBER,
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
    subprogress as _raw_subprogress,
)


def subprogress(t: float, t0: float, t1: float) -> float:
    return clamp01(_raw_subprogress(t, t0, t1))


# ---------------------------------------------------------------------------
# Verified Empirical Data (from studies/scaleregime/analysis_final & figures)
# ---------------------------------------------------------------------------

# Scene 1: Depth-band within-layer BPR (p=0.90) across Early / Mid / Late thirds
DENSE_DEPTH_CURVES = [
    ("Qwen3-0.6B", 4.16, 2.11, 13.36, False),
    ("Qwen3-1.7B", 7.12, 1.83, None, True),   # Late ΔNLL_nat = -0.003 < 0
    ("Qwen3-4B", 9.10, 1.38, 48.66, False),
    ("Qwen3-8B", 8.01, 1.24, 16.58, False),
    ("Qwen3-14B", 9.51, 1.52, 11.77, False),
    ("Qwen3-32B", 14.01, 1.32, 7.72, False),
]

MOE_DEPTH_CURVES = [
    ("OLMoE-1B-7B", 3.10, 1.46, 4.63),
    ("Qwen3-30B-A3B", 9.79, 1.07, 5.42),
    ("Qwen3-30B-A3B-Base", 6.59, 1.00, 7.54),
    ("Qwen3.6-35B-A3B", 3.36, 1.18, 3.34),
]

# Scene 4: Middle-band causal dissection ratios (w4_summary.json, 14 runs)
# (short_label, family_tag, rescaled_vs_native, iso_vs_native, near_zero_denom)
W4_DISSECTION = [
    ("Q3-0.6B", "dense", 1.0393, 0.4206, False),
    ("Q3-1.7B", "dense", 1.0252, 0.2987, False),
    ("Q3-4B", "dense", 0.9220, 0.7396, False),
    ("Q3-4B-Base", "dense", 1.0705, 0.4184, False),
    ("Q3-8B", "dense", 0.9672, 0.5601, False),
    ("Q3-14B", "dense", 0.8890, 0.6867, False),
    ("Q3-32B", "dense", 0.9402, 0.2709, False),
    ("OLMoE", "moe", 0.9119, 0.8177, False),
    ("Q3-30B-A3B", "moe", 1.0034, 0.5692, False),
    ("G4-E2B*", "gemma", 0.8900, 0.0000, True),   # raw |ΔNLL_mid|=0.019 <= 0.05 (iso=+0.0008)
    ("G4-E4B", "gemma", 1.0290, -0.0058, False),
    ("G4-26B D", "gemma", 0.9956, -0.0186, False),
    ("G4-26B M", "gemma", 0.9719, -0.0042, False),
    ("G4-31B", "gemma", 1.0071, -0.0054, False),
]

# Scene 5: Blind zero-parameter global Iso/Nat confirmation across Gemma 4 (4/4)
GEMMA4_BLIND_ISO = [
    ("gemma-4-E2B-it", -0.0005),
    ("gemma-4-E4B-it", -0.0007),
    ("gemma-4-31B-it", -0.0010),
    ("gemma-4-26B-A4B (comb.)", -0.0079),
]


# ---------------------------------------------------------------------------
# Local Drawing Utilities
# ---------------------------------------------------------------------------

def _u_curve_points(y0: float, y1: float, y2: float | None, n_pts: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Build a C1-smooth U-curve in log space passing exactly through Early/Mid/Late with min slope at Mid."""
    ly0 = math.log(y0)
    ly1 = math.log(y1)
    s_left = np.linspace(0.0, 1.0, n_pts)
    x_left = s_left
    y_left = np.exp(ly0 + (ly1 - ly0) * (1.0 - (1.0 - s_left) ** 2))
    if y2 is None:
        return x_left, y_left
    ly2 = math.log(y2)
    s_right = np.linspace(0.0, 1.0, n_pts)[1:]
    x_right = 1.0 + s_right
    y_right = np.exp(ly1 + (ly2 - ly1) * (s_right ** 2))
    return np.concatenate([x_left, x_right]), np.concatenate([y_left, y_right])


def _truncate_curve(xs: np.ndarray, ys: np.ndarray, frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Clip a curve to progress frac in [0, 1] along x."""
    frac = clamp01(frac)
    if frac <= 0.0:
        return xs[:1], ys[:1]
    if frac >= 1.0:
        return xs, ys
    x_max = lerp(float(xs[0]), float(xs[-1]), frac)
    mask = xs <= x_max
    xc = xs[mask]
    yc = ys[mask]
    if len(xc) == 0:
        return xs[:1], ys[:1]
    if xc[-1] < x_max and len(xc) < len(xs):
        y_end = float(np.interp(x_max, xs, ys))
        xc = np.append(xc, x_max)
        yc = np.append(yc, y_end)
    return xc, yc


def _draw_polar_backdrop(ax, r_max: float = 1.15, alpha: float = 1.0, show_outer: bool = True):
    """Draw a subtle 3Blue1Brown-style polar + Cartesian coordinate plane."""
    ax.set_facecolor(BG_PANEL)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(1.1)

    # Subtle Cartesian grid lines
    for g in np.linspace(-0.2, 1.2, 8):
        ax.axvline(g, color=GRID, lw=0.7, alpha=0.55 * alpha, zorder=0)
        ax.axhline(g, color=GRID, lw=0.7, alpha=0.55 * alpha, zorder=0)

    # Principal axes
    ax.axhline(0.0, color=BORDER, lw=1.1, alpha=0.9 * alpha, zorder=1)
    ax.axvline(0.0, color=BORDER, lw=1.1, alpha=0.9 * alpha, zorder=1)

    # Subtle concentric rings
    radii = (0.35, 0.64, 1.02) if show_outer else (0.35, 0.64)
    for r in radii:
        c = Circle((0.0, 0.0), r, fill=False, ec=BORDER, lw=0.9, ls=":", alpha=0.75 * alpha, zorder=1)
        ax.add_patch(c)

    ax.scatter([0.0], [0.0], color=TEXT, s=28, alpha=alpha, zorder=10)
    ax.set_xticks([])
    ax.set_yticks([])


def _draw_arc(ax, radius: float, deg0: float, deg1: float, color: str, lw: float = 2.4,
              alpha: float = 1.0, zorder: int = 5, ls: str = "-"):
    th = np.deg2rad(np.linspace(deg0, deg1, 64))
    xs = radius * np.cos(th)
    ys = radius * np.sin(th)
    if ls == "-":
        draw_glow_line(ax, xs, ys, color=color, lw=lw, alpha=alpha, zorder=zorder)
    else:
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, alpha=alpha, zorder=zorder)


# ---------------------------------------------------------------------------
# Scene 1 — The Universal U-Shaped Depth Profile
# ---------------------------------------------------------------------------

def render_scene_1(fig: plt.Figure, u: float, _gu: float) -> None:
    overlay = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    overlay.set_xlim(0, 1)
    overlay.set_ylim(0, 1)
    overlay.axis("off")

    title_a = 0.25 + 0.75 * subprogress(u, 0.0, 0.14)
    overlay.text(
        0.045, 0.858,
        "1. Universal U-Shaped Depth Profile (11/11 Models)",
        color=TEXT, fontsize=17.5, fontweight="bold", ha="left", va="center", alpha=title_a,
    )
    overlay.text(
        0.045, 0.825,
        "Basis privilege plunges in the middle third across both dense models and MoEs at 90% pruning",
        color=MUTED, fontsize=11.5, ha="left", va="center", alpha=title_a,
    )

    # Main depth chart
    ax = fig.add_axes([0.095, 0.195, 0.525, 0.59])
    ax.set_facecolor(BG_PANEL)
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)

    ax.set_yscale("log")
    ax.set_xlim(-0.18, 2.20)
    ax.set_ylim(0.62, 85.0)
    ax.set_xticks([0.0, 1.0, 2.0])
    ax.set_xticklabels(["Early\n(0–33%)", "Middle\n(33–67%)", "Late\n(67–100%)"], fontsize=11.0, color=TEXT)
    ax.set_yticks([1, 2, 5, 10, 25, 50])
    ax.set_yticklabels(["1×", "2×", "5×", "10×", "25×", "50×"], fontsize=10.5, color=MUTED)
    ax.set_ylabel("Within-Layer Basis Privilege Ratio (log)", fontsize=11.5, color=TEXT, labelpad=8)
    ax.grid(axis="y", color=GRID, lw=0.8, alpha=0.65, zorder=0)

    # Shaded middle band & null reference line
    band_a = subprogress(u, 0.06, 0.25)
    ax.axvspan(0.76, 1.24, color=ROSE, alpha=0.08 * band_a, zorder=0)
    ax.axhline(1.0, color=DIM, ls="--", lw=1.4, alpha=0.9 * band_a, zorder=1)
    ax.text(0.03, 0.86, "Basis-invariant null (1.0×)", color=MUTED, fontsize=9.2,
            ha="left", va="top", alpha=band_a, zorder=2)

    # Animate U-curves drawing smoothly from Early -> Mid -> Late
    draw_u = subprogress(u, 0.06, 0.60)
    # Dense curves (CYAN)
    for idx, (name, e, m, l, late_neg) in enumerate(DENSE_DEPTH_CURVES):
        xs_full, ys_full = _u_curve_points(e, m, l)
        # Stagger slight start per curve
        local_frac = subprogress(draw_u, idx * 0.03, 0.72 + idx * 0.04)
        if local_frac <= 0.01:
            continue
        xs_c, ys_c = _truncate_curve(xs_full, ys_full, local_frac)
        draw_glow_line(ax, xs_c, ys_c, color=CYAN, lw=1.9, alpha=0.72, zorder=3)
        # Endpoints
        if local_frac > 0.02:
            ax.scatter([xs_c[0]], [ys_c[0]], color=CYAN, s=26, alpha=0.85, zorder=4)
        if local_frac > 0.50 and (not late_neg or local_frac > 0.90):
            mid_idx = int(np.argmin(np.abs(xs_c - 1.0)))
            if abs(xs_c[mid_idx] - 1.0) < 0.06:
                ax.scatter([1.0], [m], color=CYAN, s=30, alpha=0.9, zorder=4)
        if not late_neg and local_frac > 0.95:
            ax.scatter([2.0], [l], color=CYAN, s=26, alpha=0.85, zorder=4)
        if late_neg and local_frac > 0.85:
            # 1.7B Late ΔNLL_nat < 0: clean upward dashed ray
            t_arr = subprogress(local_frac, 0.85, 1.0)
            x_tip = lerp(1.0, 1.65, t_arr)
            y_tip = math.exp(lerp(math.log(m), math.log(24.0), t_arr))
            ax.plot([1.0, x_tip], [m, y_tip], color=CYAN, ls="--", lw=1.6, alpha=0.8, zorder=3)
            if t_arr > 0.85:
                draw_glow_arrow(ax, 1.56, 17.5, 1.67, 25.5, color=CYAN, lw=1.6, head_scale=11.0, alpha=0.85, zorder=4)

    # MoE curves (AMBER)
    for idx, (name, e, m, l) in enumerate(MOE_DEPTH_CURVES):
        xs_full, ys_full = _u_curve_points(e, m, l)
        local_frac = subprogress(draw_u, 0.14 + idx * 0.04, 0.82 + idx * 0.04)
        if local_frac <= 0.01:
            continue
        xs_c, ys_c = _truncate_curve(xs_full, ys_full, local_frac)
        draw_glow_line(ax, xs_c, ys_c, color=AMBER, lw=2.3, alpha=0.90, zorder=5)
        ax.scatter([xs_c[0]], [ys_c[0]], color=AMBER, marker="D", s=30, alpha=0.95, zorder=6)
        if abs(xs_c[-1] - 1.0) < 0.06 or xs_c[-1] >= 1.0:
            ax.scatter([1.0], [m], color=AMBER, marker="D", s=34, alpha=0.95, zorder=6)
        if local_frac > 0.95:
            ax.scatter([2.0], [l], color=AMBER, marker="D", s=30, alpha=0.95, zorder=6)

    # Clean 2-entry legend via proxy lines (avoids duplicate bloom handles)
    leg_a = subprogress(u, 0.12, 0.30)
    if leg_a > 0.05:
        ax.plot([], [], color=CYAN, lw=2.2, alpha=0.85, label="Qwen3 Dense (0.6B–32B)")
        ax.plot([], [], color=AMBER, lw=2.4, marker="D", ms=5.0, alpha=0.95, label="MoE (OLMoE, 30B-A3B, 35B-A3B)")
        leg = ax.legend(
            loc="upper center",
            frameon=True,
            facecolor=BG_CARD,
            edgecolor=BORDER,
            fontsize=9.5,
            framealpha=0.92 * leg_a,
        )
        for txt in leg.get_texts():
            txt.set_color(TEXT)
            txt.set_alpha(leg_a)

    # Mid-band exact range callouts
    call_a = subprogress(u, 0.45, 0.68)
    if call_a > 0.02:
        ax.text(
            1.0, 5.4, "Dense mid:\n1.24–2.11×",
            color=CYAN, fontsize=9.8, fontweight="bold", ha="center", va="bottom",
            alpha=call_a,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": BG_CARD, "edgecolor": CYAN, "lw": 1.0, "alpha": 0.92 * call_a},
            zorder=8,
        )
        ax.annotate(
            "", xy=(1.0, 2.25), xytext=(1.0, 5.1),
            arrowprops={"arrowstyle": "->", "color": CYAN, "lw": 1.3, "alpha": 0.85 * call_a},
            zorder=7,
        )
        ax.text(
            1.36, 0.86, "MoE mid: 1.00–1.46×",
            color=AMBER, fontsize=9.8, fontweight="bold", ha="left", va="top",
            alpha=call_a,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": BG_CARD, "edgecolor": AMBER, "lw": 1.0, "alpha": 0.92 * call_a},
            zorder=8,
        )
        ax.annotate(
            "", xy=(1.04, 1.07), xytext=(1.35, 0.85),
            arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.3, "alpha": 0.85 * call_a},
            zorder=7,
        )

    # Right Insight Cards
    c1_a = subprogress(u, 0.14, 0.34)
    if c1_a > 0.02:
        draw_card(overlay, 0.65, 0.535, 0.31, 0.250, fc=BG_CARD, ec=BORDER, lw=1.3, alpha=0.94 * c1_a)
        overlay.text(0.672, 0.745, "Three Functional Regimes", color=CYAN, fontsize=13.0, fontweight="bold", va="center", alpha=c1_a)
        overlay.text(0.672, 0.692, "• Early (0–33%):  3.1–14.0×  (lexical & outliers)", color=TEXT, fontsize=10.6, va="center", alpha=c1_a)
        overlay.text(0.672, 0.640, "• Middle (33–67%):  1.00–2.11×  (near-isotropic)", color=AMBER, fontsize=10.6, fontweight="bold", va="center", alpha=c1_a)
        overlay.text(0.672, 0.588, "• Late (67–100%):  3.3–48.7×  (output logits)", color=TEXT, fontsize=10.6, va="center", alpha=c1_a)

    c2_a = subprogress(u, 0.58, 0.84)
    if c2_a > 0.02:
        draw_card(overlay, 0.65, 0.195, 0.31, 0.305, fc="#161425", ec=ROSE, lw=1.6, alpha=0.95 * c2_a)
        overlay.text(0.672, 0.460, "The Geometric Puzzle", color=ROSE, fontsize=13.5, fontweight="bold", va="center", alpha=c2_a)
        overlay.text(
            0.672, 0.382,
            "When we prune 90% of middle-layer\nneurons, what actually causes the loss?",
            color=TEXT, fontsize=11.2, va="center", linespacing=1.4, alpha=c2_a,
        )
        # Two hypothesis chips
        draw_card(overlay, 0.672, 0.228, 0.128, 0.088, fc=BG_PANEL, ec=AMBER, lw=1.2, alpha=0.95 * c2_a, radius=0.010, zorder=4)
        overlay.text(0.736, 0.286, "Norm Shrink", color=AMBER, fontsize=10.2, fontweight="bold", ha="center", va="center", alpha=c2_a, zorder=5)
        overlay.text(0.736, 0.250, r"$\|\tilde{\mathbf{y}}\| < \|\mathbf{y}\|$", color=MUTED, fontsize=9.8, ha="center", va="center", alpha=c2_a, zorder=5)

        draw_card(overlay, 0.814, 0.228, 0.128, 0.088, fc=BG_PANEL, ec=ROSE, lw=1.2, alpha=0.95 * c2_a, radius=0.010, zorder=4)
        overlay.text(0.878, 0.286, "Angular Tilt", color=ROSE, fontsize=10.2, fontweight="bold", ha="center", va="center", alpha=c2_a, zorder=5)
        overlay.text(0.878, 0.250, r"angle $\theta > 0$", color=MUTED, fontsize=9.8, ha="center", va="center", alpha=c2_a, zorder=5)


# ---------------------------------------------------------------------------
# Scene 2 — Polar Geometry of Pruning Error
# ---------------------------------------------------------------------------

def render_scene_2(fig: plt.Figure, u: float, _gu: float) -> None:
    overlay = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    overlay.set_xlim(0, 1)
    overlay.set_ylim(0, 1)
    overlay.axis("off")

    title_a = 0.25 + 0.75 * subprogress(u, 0.0, 0.14)
    overlay.text(
        0.045, 0.858,
        "2. Polar Geometry of Pruning Error",
        color=TEXT, fontsize=17.5, fontweight="bold", ha="left", va="center", alpha=title_a,
    )
    overlay.text(
        0.045, 0.825,
        r"Any MLP write error $\Delta\mathbf{y} = \mathbf{y}_{\mathrm{pruned}} - \mathbf{y}$ separates into orthogonal radial and angular components",
        color=MUTED, fontsize=11.3, ha="left", va="center", alpha=title_a,
    )

    # 2D Polar Vector Stage
    ax = fig.add_axes([0.048, 0.155, 0.525, 0.64])
    ax.set_aspect("equal")
    ax.set_xlim(-0.18, 1.32)
    ax.set_ylim(-0.14, 1.08)
    _draw_polar_backdrop(ax, alpha=subprogress(u, 0.0, 0.20), show_outer=True)

    # Vector definitions
    r_y = 1.02
    deg_y = 24.0
    rad_y = math.radians(deg_y)
    yx, yy = r_y * math.cos(rad_y), r_y * math.sin(rad_y)

    r_p = 0.64
    deg_p = 60.0
    rad_p = math.radians(deg_p)
    px, py = r_p * math.cos(rad_p), r_p * math.sin(rad_p)

    # Intermediate radially shrunk point along original ray
    rx, ry = r_p * math.cos(rad_y), r_p * math.sin(rad_y)

    # Phase 1: Unpruned vector y (CYAN)
    y_prog = subprogress(u, 0.03, 0.18)
    if y_prog > 0.01:
        draw_glow_arrow(ax, 0.0, 0.0, yx * y_prog, yy * y_prog, color=CYAN, lw=3.2, head_scale=17.0, alpha=1.0, zorder=6)
        if y_prog > 0.65:
            la = subprogress(y_prog, 0.65, 1.0)
            ax.text(yx + 0.02, yy + 0.045, r"$\mathbf{y} = W_{\mathrm{down}}\mathbf{h}$",
                    color=CYAN, fontsize=13.5, fontweight="bold", ha="left", va="bottom", alpha=la, zorder=9)

    # Phase 2: Pruned vector y_pruned (ROSE) morphing out from y
    p_prog = subprogress(u, 0.14, 0.36)
    if p_prog > 0.01:
        cur_r = lerp(r_y, r_p, p_prog)
        cur_deg = lerp(deg_y, deg_p, p_prog)
        cur_rad = math.radians(cur_deg)
        cx, cy = cur_r * math.cos(cur_rad), cur_r * math.sin(cur_rad)
        draw_glow_arrow(ax, 0.0, 0.0, cx, cy, color=ROSE, lw=3.0, head_scale=16.5, alpha=1.0, zorder=7)
        if p_prog > 0.70:
            pa = subprogress(p_prog, 0.70, 1.0)
            ax.text(px - 0.03, py + 0.045, r"$\mathbf{y}_{\mathrm{pruned}}$",
                    color=ROSE, fontsize=13.5, fontweight="bold", ha="right", va="bottom", alpha=pa, zorder=9)
            # Subtle error chord Δy
            ax.plot([yx, px], [yy, py], color=DIM, ls="--", lw=1.4, alpha=0.8 * pa, zorder=4)
            ax.text(0.67, 0.54, r"$\Delta\mathbf{y}$", color=MUTED, fontsize=11.0, ha="left", va="bottom", alpha=pa, zorder=8)

    # Phase 3: Orthogonal polar decomposition (radial segment + angular arc)
    decomp_prog = subprogress(u, 0.34, 0.72)
    if decomp_prog > 0.01:
        # 3a: Radial norm shrinkage segment along y's ray (AMBER)
        rad_p_seg = subprogress(decomp_prog, 0.0, 0.55)
        nx, ny = math.sin(rad_y), -math.cos(rad_y)  # outward normal below ray
        off = 0.065
        ax.scatter([rx], [ry], color=AMBER, s=42, alpha=rad_p_seg, zorder=8)
        # Highlighted radial shrinkage segment on the ray
        x_end_seg = lerp(yx, rx, rad_p_seg)
        y_end_seg = lerp(yy, ry, rad_p_seg)
        draw_glow_line(ax, [yx, x_end_seg], [yy, y_end_seg], color=AMBER, lw=3.4, alpha=0.95, zorder=7)
        if rad_p_seg > 0.55:
            ra = subprogress(rad_p_seg, 0.55, 1.0)
            # Offset bracket below ray
            ax.plot([rx + nx * off, yx + nx * off], [ry + ny * off, yy + ny * off], color=AMBER, lw=1.5, alpha=ra, zorder=6)
            for bx, by in ((rx, ry), (yx, yy)):
                ax.plot([bx + nx * 0.02, bx + nx * (off + 0.02)], [by + ny * 0.02, by + ny * (off + 0.02)],
                        color=AMBER, lw=1.2, alpha=ra, zorder=6)
            ax.text(0.84, 0.16, "Radial norm\nshrinkage", color=AMBER, fontsize=11.0, fontweight="bold",
                    ha="center", va="top", alpha=ra, zorder=9)

        # 3b: Angular tilt arc at radius r_p (VIOLET / ROSE)
        ang_p_seg = subprogress(decomp_prog, 0.30, 0.95)
        if ang_p_seg > 0.02:
            deg_cur = lerp(deg_y, deg_p, ang_p_seg)
            # Subtle wedge fill
            wedge = Wedge((0.0, 0.0), r_p, deg_y, deg_cur, facecolor=VIOLET, edgecolor="none", alpha=0.14 * ang_p_seg, zorder=2)
            ax.add_patch(wedge)
            _draw_arc(ax, r_p, deg_y, deg_cur, color=VIOLET, lw=2.8, alpha=0.95, zorder=6)
            # Small orthogonal right-angle marker at (rx, ry) where ray meets circle
            if ang_p_seg > 0.35:
                oa = subprogress(ang_p_seg, 0.35, 0.70)
                s_box = 0.048
                ux_r, uy_r = math.cos(rad_y), math.sin(rad_y)
                tx_r, ty_r = -math.sin(rad_y), math.cos(rad_y)
                p1 = (rx + s_box * ux_r, ry + s_box * uy_r)
                p2 = (p1[0] + s_box * tx_r, p1[1] + s_box * ty_r)
                p3 = (rx + s_box * tx_r, ry + s_box * ty_r)
                ax.plot([p1[0], p2[0], p3[0]], [p1[1], p2[1], p3[1]], color=MINT, lw=1.4, alpha=0.9 * oa, zorder=8)
            if ang_p_seg > 0.65:
                ta = subprogress(ang_p_seg, 0.65, 1.0)
                mid_rad = math.radians(0.5 * (deg_y + deg_p))
                ax.text(0.46 * math.cos(mid_rad), 0.46 * math.sin(mid_rad), r"$\theta$",
                        color=WHITE, fontsize=14.0, fontweight="bold", ha="center", va="center", alpha=ta, zorder=9)
                ax.text(0.55, 0.77, "Angular tilt\n" + r"($r \perp \theta$)",
                        color=VIOLET, fontsize=11.0, fontweight="bold", ha="left", va="bottom", alpha=ta, zorder=9)
                ax.annotate(
                    "", xy=(0.70 * math.cos(mid_rad), 0.70 * math.sin(mid_rad)), xytext=(0.56, 0.76),
                    arrowprops={"arrowstyle": "->", "color": VIOLET, "lw": 1.3, "alpha": 0.85 * ta},
                    zorder=8,
                )

    # Right Explanatory Cards
    c1_a = subprogress(u, 0.14, 0.36)
    if c1_a > 0.02:
        draw_card(overlay, 0.60, 0.605, 0.355, 0.190, fc=BG_CARD, ec=CYAN, lw=1.3, alpha=0.94 * c1_a)
        overlay.text(0.622, 0.755, "90% Native Pruning", color=CYAN, fontsize=13.0, fontweight="bold", va="center", alpha=c1_a)
        overlay.text(
            0.622, 0.675,
            "Drops the 90% smallest neurons by |h|,\n"
            r"mapping $\mathbf{y} \longrightarrow \mathbf{y}_{\mathrm{pruned}}$ in $\mathbb{R}^{d_{\mathrm{model}}}$.",
            color=TEXT, fontsize=10.8, va="center", linespacing=1.42, alpha=c1_a,
        )

    c2_a = subprogress(u, 0.48, 0.70)
    if c2_a > 0.02:
        draw_card(overlay, 0.60, 0.380, 0.355, 0.195, fc=BG_CARD, ec=AMBER, lw=1.3, alpha=0.94 * c2_a)
        overlay.text(0.622, 0.535, "1. Radial Norm Shrinkage", color=AMBER, fontsize=13.0, fontweight="bold", va="center", alpha=c2_a)
        overlay.text(
            0.622, 0.452,
            r"Shrinks magnitude ($\|\mathbf{y}_{\mathrm{pruned}}\| < \|\mathbf{y}\|$)" "\n"
            r"while preserving exact write direction $\hat{\mathbf{y}}$.",
            color=TEXT, fontsize=10.8, va="center", linespacing=1.42, alpha=c2_a,
        )

    c3_a = subprogress(u, 0.66, 0.88)
    if c3_a > 0.02:
        draw_card(overlay, 0.60, 0.155, 0.355, 0.195, fc=BG_CARD, ec=VIOLET, lw=1.3, alpha=0.94 * c3_a)
        overlay.text(0.622, 0.310, r"2. Angular Tilt ($\theta$)", color=VIOLET, fontsize=13.0, fontweight="bold", va="center", alpha=c3_a)
        overlay.text(
            0.622, 0.227,
            r"Rotates write direction by angle $\theta$ away" "\n"
            r"from $\mathbf{y}$, orthogonal to the radial ray.",
            color=TEXT, fontsize=10.8, va="center", linespacing=1.42, alpha=c3_a,
        )


# ---------------------------------------------------------------------------
# Scene 3 — Two Surgical Interventions
# ---------------------------------------------------------------------------

def render_scene_3(fig: plt.Figure, u: float, _gu: float) -> None:
    overlay = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    overlay.set_xlim(0, 1)
    overlay.set_ylim(0, 1)
    overlay.axis("off")

    title_a = 0.25 + 0.75 * subprogress(u, 0.0, 0.14)
    overlay.text(
        0.045, 0.858,
        "3. Two Surgical Counterfactual Interventions",
        color=TEXT, fontsize=17.5, fontweight="bold", ha="left", va="center", alpha=title_a,
    )
    overlay.text(
        0.045, 0.825,
        "Exact middle-band geometry controls separating pure directional tilt from pure radial scaling",
        color=MUTED, fontsize=11.3, ha="left", va="center", alpha=title_a,
    )

    # Outer symmetric cards
    card_a = subprogress(u, 0.03, 0.20)
    draw_card(overlay, 0.045, 0.150, 0.440, 0.640, fc=BG_CARD, ec=ROSE, lw=1.4, alpha=0.94 * card_a)
    draw_card(overlay, 0.515, 0.150, 0.440, 0.640, fc=BG_CARD, ec=AMBER, lw=1.4, alpha=0.94 * card_a)

    # Left Card Headers
    overlay.text(0.068, 0.752, "Rescaled Native", color=ROSE, fontsize=15.0, fontweight="bold", va="center", alpha=card_a)
    overlay.text(0.462, 0.752, "Pure Angular", color=ROSE, fontsize=10.5, fontweight="bold", ha="right", va="center", alpha=card_a)
    overlay.text(0.068, 0.715, r"Stretch $\mathbf{y}_{\mathrm{pruned}}$ radially back to exact $\|\mathbf{y}\|$",
                 color=MUTED, fontsize=10.8, va="center", alpha=card_a)

    # Right Card Headers
    overlay.text(0.538, 0.752, "Isotropic Shrink", color=AMBER, fontsize=15.0, fontweight="bold", va="center", alpha=card_a)
    overlay.text(0.932, 0.752, "Pure Radial", color=AMBER, fontsize=10.5, fontweight="bold", ha="right", va="center", alpha=card_a)
    overlay.text(0.538, 0.715, r"Scale $\mathbf{y}$ down to exact $\|\mathbf{y}_{\mathrm{pruned}}\|$ along ray",
                 color=MUTED, fontsize=10.8, va="center", alpha=card_a)

    # Shared geometry parameters
    r_y = 1.00
    r_p = 0.62
    deg_y = 24.0
    deg_p = 60.0
    rad_y = math.radians(deg_y)
    rad_p = math.radians(deg_p)
    yx, yy = r_y * math.cos(rad_y), r_y * math.sin(rad_y)
    px, py = r_p * math.cos(rad_p), r_p * math.sin(rad_p)
    sx, sy = r_y * math.cos(rad_p), r_y * math.sin(rad_p)
    ix, iy = r_p * math.cos(rad_y), r_p * math.sin(rad_y)

    # ---- LEFT AXES: Rescaled Native ----
    ax_l = fig.add_axes([0.072, 0.255, 0.386, 0.435])
    ax_l.set_aspect("equal")
    ax_l.set_xlim(-0.15, 1.24)
    ax_l.set_ylim(-0.12, 1.12)
    _draw_polar_backdrop(ax_l, alpha=card_a, show_outer=True)

    # Reference y (dashed CYAN) & outer ring highlight
    _draw_arc(ax_l, r_y, 0.0, 88.0, color=CYAN, lw=1.1, alpha=0.45 * card_a, zorder=2, ls="--")
    draw_glow_arrow(ax_l, 0.0, 0.0, yx, yy, color=CYAN, lw=2.0, head_scale=13.5, alpha=0.45 * card_a, zorder=3)
    ax_l.text(yx + 0.02, yy + 0.03, r"$\mathbf{y}$", color=CYAN, fontsize=11.5, alpha=0.75 * card_a, zorder=4)

    # Starting y_pruned ghost + animated stretch to ||y||
    stretch_u = subprogress(u, 0.14, 0.62)
    cur_r_l = lerp(r_p, r_y, stretch_u)
    cx_l, cy_l = cur_r_l * math.cos(rad_p), cur_r_l * math.sin(rad_p)

    # Ghost pruned dot
    ax_l.scatter([px], [py], color=ROSE, s=36, alpha=0.65 * card_a, zorder=5)
    ax_l.text(px - 0.05, py + 0.04, r"$\mathbf{y}_{\mathrm{pruned}}$", color=ROSE, fontsize=10.5, ha="right", va="bottom", alpha=0.85 * card_a, zorder=5)

    # Active stretched vector
    draw_glow_arrow(ax_l, 0.0, 0.0, cx_l, cy_l, color=ROSE, lw=3.1, head_scale=16.5, alpha=card_a, zorder=7)
    if stretch_u > 0.15:
        # Radial stretch rail
        ax_l.plot([px, cx_l], [py, cy_l], color=WHITE, lw=1.2, ls=":", alpha=0.65 * stretch_u, zorder=4)
    if stretch_u > 0.70:
        la = subprogress(stretch_u, 0.70, 1.0)
        # Lock ring at outer circle + angular wedge
        wedge_l = Wedge((0.0, 0.0), r_y, deg_y, deg_p, facecolor=ROSE, edgecolor="none", alpha=0.14 * la, zorder=2)
        ax_l.add_patch(wedge_l)
        _draw_arc(ax_l, r_y, deg_y, deg_p, color=ROSE, lw=2.5, alpha=0.95 * la, zorder=6)
        ax_l.scatter([sx], [sy], color=WHITE, s=46, alpha=la, zorder=9)
        ax_l.text(sx + 0.03, sy + 0.03, r"$\mathbf{y}_{\mathrm{rescaled}}$", color=ROSE, fontsize=12.0, fontweight="bold",
                  ha="left", va="bottom", alpha=la, zorder=9)
        mid_rad = math.radians(0.5 * (deg_y + deg_p))
        ax_l.text(0.84 * math.cos(mid_rad), 0.84 * math.sin(mid_rad), r"$\theta$", color=WHITE,
                  fontsize=13.0, fontweight="bold", ha="center", va="center", alpha=la, zorder=9)

    # ---- RIGHT AXES: Isotropic Shrink ----
    ax_r = fig.add_axes([0.542, 0.255, 0.386, 0.435])
    ax_r.set_aspect("equal")
    ax_r.set_xlim(-0.15, 1.24)
    ax_r.set_ylim(-0.12, 1.12)
    _draw_polar_backdrop(ax_r, alpha=card_a, show_outer=True)

    # Reference y (dashed CYAN) & target radius circle r_p
    _draw_arc(ax_r, r_p, 0.0, 88.0, color=AMBER, lw=1.2, alpha=0.50 * card_a, zorder=2, ls="--")
    draw_glow_arrow(ax_r, 0.0, 0.0, yx, yy, color=CYAN, lw=2.0, head_scale=13.5, alpha=0.45 * card_a, zorder=3)
    ax_r.text(yx + 0.02, yy + 0.03, r"$\mathbf{y}$", color=CYAN, fontsize=11.5, alpha=0.75 * card_a, zorder=4)
    # Ghost y_pruned tip on target circle for matched radius reference
    ax_r.scatter([px], [py], color=ROSE, s=30, alpha=0.55 * card_a, zorder=4)
    ax_r.text(px - 0.03, py + 0.04, r"$\|\mathbf{y}_{\mathrm{pruned}}\|$", color=ROSE, fontsize=9.8,
              ha="right", va="bottom", alpha=0.75 * card_a, zorder=4)

    # Animated shrink along ray deg_y
    shrink_u = subprogress(u, 0.18, 0.68)
    cur_r_r = lerp(r_y, r_p, shrink_u)
    cx_r, cy_r = cur_r_r * math.cos(rad_y), cur_r_r * math.sin(rad_y)
    draw_glow_arrow(ax_r, 0.0, 0.0, cx_r, cy_r, color=AMBER, lw=3.1, head_scale=16.5, alpha=card_a, zorder=7)
    if shrink_u > 0.15:
        draw_glow_line(ax_r, [cx_r, yx], [cy_r, yy], color=AMBER, lw=1.8, alpha=0.55 * shrink_u, zorder=4)
    if shrink_u > 0.70:
        ra = subprogress(shrink_u, 0.70, 1.0)
        ax_r.scatter([ix], [iy], color=WHITE, s=46, alpha=ra, zorder=9)
        ax_r.text(ix - 0.06, iy + 0.06, r"$c\cdot\mathbf{y}$", color=AMBER, fontsize=12.5, fontweight="bold",
                  ha="right", va="bottom", alpha=ra, zorder=9)
        ax_r.text(0.75, 0.14, r"$\theta = 0^\circ$ (exact ray)", color=MINT, fontsize=10.5, fontweight="bold",
                  ha="center", va="top", alpha=ra, zorder=9)

    # Bottom Metric Badges inside each card
    badge_a = subprogress(u, 0.20, 0.45)
    if badge_a > 0.02:
        # Left badge
        draw_card(overlay, 0.068, 0.172, 0.394, 0.065, fc=BG_PANEL, ec=BORDER, lw=1.0, alpha=0.95 * badge_a, radius=0.010, zorder=5)
        overlay.text(0.168, 0.205, "Radial shrink: 0%", color=MINT, fontsize=10.8, fontweight="bold", ha="center", va="center", alpha=badge_a, zorder=6)
        overlay.text(0.265, 0.205, "|", color=BORDER, fontsize=11.5, ha="center", va="center", alpha=badge_a, zorder=6)
        overlay.text(0.362, 0.205, "Angular error: 100%", color=ROSE, fontsize=10.8, fontweight="bold", ha="center", va="center", alpha=badge_a, zorder=6)

        # Right badge
        draw_card(overlay, 0.538, 0.172, 0.394, 0.065, fc=BG_PANEL, ec=BORDER, lw=1.0, alpha=0.95 * badge_a, radius=0.010, zorder=5)
        overlay.text(0.638, 0.205, "Radial shrink: 100%", color=AMBER, fontsize=10.8, fontweight="bold", ha="center", va="center", alpha=badge_a, zorder=6)
        overlay.text(0.735, 0.205, "|", color=BORDER, fontsize=11.5, ha="center", va="center", alpha=badge_a, zorder=6)
        overlay.text(0.832, 0.205, "Angular error: 0%", color=MINT, fontsize=10.8, fontweight="bold", ha="center", va="center", alpha=badge_a, zorder=6)


# ---------------------------------------------------------------------------
# Scene 4 — Angular Distortion Drives Middle-Layer Loss (14/14 Models)
# ---------------------------------------------------------------------------

def render_scene_4(fig: plt.Figure, u: float, _gu: float) -> None:
    overlay = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    overlay.set_xlim(0, 1)
    overlay.set_ylim(0, 1)
    overlay.axis("off")

    title_a = 0.25 + 0.75 * subprogress(u, 0.0, 0.12)
    overlay.text(
        0.045, 0.858,
        "4. Angular Distortion Drives Middle-Layer Loss (14/14 Models)",
        color=TEXT, fontsize=17.5, fontweight="bold", ha="left", va="center", alpha=title_a,
    )
    overlay.text(
        0.045, 0.825,
        "Restoring radial norm preserves 89–107% of loss; pure radial shrinkage drops lower and vanishes on Gemma 4",
        color=MUTED, fontsize=11.3, ha="left", va="center", alpha=title_a,
    )

    ax = fig.add_axes([0.075, 0.240, 0.885, 0.485])
    ax.set_facecolor(BG_PANEL)
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)

    n = len(W4_DISSECTION)
    xs = np.arange(n, dtype=float)
    w = 0.36

    ax.set_xlim(-0.65, n - 0.35)
    ax.set_ylim(-0.27, 1.28)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00, 1.25])
    ax.set_yticklabels(["0.00", "0.25", "0.50", "0.75", "1.00×", "1.25"], fontsize=10.0, color=MUTED)
    ax.set_ylabel("Ratio to Native Mid-Band ΔNLL", fontsize=11.2, color=TEXT, labelpad=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([row[0] for row in W4_DISSECTION], rotation=28, ha="right", fontsize=9.8, color=TEXT)
    ax.grid(axis="y", color=GRID, lw=0.8, alpha=0.65, zorder=0)

    # Reference lines & [0.89, 1.07] band
    ref_a = subprogress(u, 0.0, 0.16)
    ax.axhspan(0.889, 1.071, color=ROSE, alpha=0.08 * ref_a, zorder=0)
    ax.axhline(1.0, color=WHITE, ls="--", lw=1.3, alpha=0.78 * ref_a, zorder=1)
    ax.axhline(0.0, color=BORDER, lw=1.1, alpha=ref_a, zorder=1)

    # Family dividers
    ax.axvline(6.5, color=BORDER, ls=":", lw=1.3, alpha=ref_a, zorder=1)
    ax.axvline(8.5, color=BORDER, ls=":", lw=1.3, alpha=ref_a, zorder=1)

    # Group labels inside top of plot
    ax.text(3.0, 1.22, "Qwen3 Dense", color=CYAN, fontsize=10.5, fontweight="bold", ha="center", va="top", alpha=ref_a)
    ax.text(7.5, 1.22, "MoE", color=AMBER, fontsize=10.5, fontweight="bold", ha="center", va="top", alpha=ref_a)
    ax.text(11.0, 1.22, "Gemma 4  (Post-FFN Norm)", color=MINT, fontsize=10.5, fontweight="bold", ha="center", va="top", alpha=ref_a)

    # Wave 1: Rescaled Native bars (ROSE), Wave 2: Isotropic Shrink bars
    resc_wave = subprogress(u, 0.04, 0.46)
    iso_wave = subprogress(u, 0.34, 0.78)

    for i, (lbl, fam, resc_v, iso_v, is_nz) in enumerate(W4_DISSECTION):
        t_i_r = subprogress(resc_wave, i / (n + 2.0), (i + 3.0) / (n + 2.0))
        t_i_i = subprogress(iso_wave, i / (n + 2.0), (i + 3.0) / (n + 2.0))

        if is_nz:
            # Near-zero denominator box (G4-E2B*: nat=-0.019, resc=-0.017, iso=+0.0008)
            if t_i_r > 0.01:
                h_box = 0.90 * t_i_r
                ax.bar(
                    xs[i], h_box, width=w * 1.65,
                    color=BG_CARD, edgecolor=DIM, hatch="///", lw=1.1, alpha=0.82, zorder=2,
                )
            if t_i_r > 0.60:
                na = subprogress(t_i_r, 0.60, 1.0)
                ax.text(
                    xs[i], 0.45, "near-zero denom (|Δ| < 0.02)",
                    color=TEXT, fontsize=8.0, fontweight="bold", ha="center", va="center", rotation=90,
                    bbox={"boxstyle": "round,pad=0.18", "facecolor": BG_PANEL, "edgecolor": BORDER, "alpha": 0.94 * na},
                    zorder=6,
                )
            continue

        # Rescaled Native bar
        if t_i_r > 0.01:
            ax.bar(
                xs[i] - w / 2, resc_v * t_i_r, width=w * 0.90,
                color=ROSE, edgecolor="#FDA4AF", lw=0.7, alpha=0.92, zorder=3,
            )

        # Isotropic Shrink bar
        if t_i_i > 0.01:
            bar_col = MINT if fam == "gemma" else AMBER
            edge_col = "#6EE7B7" if fam == "gemma" else "#FCD34D"
            val_draw = iso_v * t_i_i
            if fam == "gemma" and abs(iso_v) < 0.03:
                ax.plot([xs[i] + w / 2 - w * 0.42, xs[i] + w / 2 + w * 0.42], [0.0, 0.0],
                        color=MINT, lw=3.2, alpha=t_i_i, zorder=5)
                ax.bar(
                    xs[i] + w / 2, val_draw, width=w * 0.90,
                    color=bar_col, edgecolor=edge_col, lw=0.8, alpha=0.92, zorder=4,
                )
            else:
                ax.bar(
                    xs[i] + w / 2, val_draw, width=w * 0.90,
                    color=bar_col, edgecolor=edge_col, lw=0.7, alpha=0.92, zorder=3,
                )

    # Top strip above plot axes (y in [0.742, 0.790]): legend left, summary chip right (zero collision with subtitle y=0.825!)
    leg_a = subprogress(u, 0.04, 0.24)
    if leg_a > 0.05:
        draw_card(overlay, 0.075, 0.742, 0.495, 0.044, fc=BG_CARD, ec=BORDER, lw=1.0, alpha=0.94 * leg_a, radius=0.008, zorder=7)
        draw_card(overlay, 0.090, 0.755, 0.018, 0.018, fc=ROSE, ec="#FDA4AF", lw=0.8, alpha=leg_a, radius=0.003, zorder=8)
        overlay.text(0.115, 0.764, "Rescaled Native (100% angular)", color=TEXT, fontsize=9.8, fontweight="bold", va="center", ha="left", alpha=leg_a, zorder=8)
        draw_card(overlay, 0.335, 0.755, 0.018, 0.018, fc=AMBER, ec="#FCD34D", lw=0.8, alpha=leg_a, radius=0.003, zorder=8)
        overlay.text(0.360, 0.764, "Isotropic Shrink (100% radial)", color=TEXT, fontsize=9.8, fontweight="bold", va="center", ha="left", alpha=leg_a, zorder=8)

    # Highlight badges after bars grow
    hi_a = subprogress(u, 0.60, 0.86)
    if hi_a > 0.02:
        # Gemma 4 zero-iso glow box & label cleanly BELOW y=0 (zero bar overlap!)
        rect = FancyBboxPatch(
            (8.62, -0.042), 4.76, 0.084,
            boxstyle="round,pad=0.0,rounding_size=0.02",
            facecolor=MINT, edgecolor=MINT, lw=1.3, alpha=0.16 * hi_a, zorder=2,
        )
        ax.add_patch(rect)
        ax.text(
            11.0, -0.155,
            "Gemma 4:  Iso / Nat ≈ 0.00",
            color=MINT, fontsize=10.2, fontweight="bold", ha="center", va="center",
            bbox={"boxstyle": "round,pad=0.20", "facecolor": BG_CARD, "edgecolor": MINT, "lw": 1.2, "alpha": 0.96 * hi_a},
            alpha=hi_a, zorder=7,
        )

        draw_card(overlay, 0.595, 0.742, 0.365, 0.044, fc=BG_CARD, ec=ROSE, lw=1.1, alpha=0.95 * hi_a, radius=0.008, zorder=7)
        overlay.text(
            0.7775, 0.764,
            "Rescaled: 0.89–1.07×  |  Qwen/OLMoE Iso: 0.27–0.82×",
            color=TEXT, fontsize=9.8, fontweight="bold", ha="center", va="center", alpha=hi_a, zorder=8,
        )


# ---------------------------------------------------------------------------
# Scene 5 — The RMSNorm Sphere (Gemma 4 Post-FFN Norm Invariance)
# ---------------------------------------------------------------------------

def render_scene_5(fig: plt.Figure, u: float, _gu: float) -> None:
    overlay = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none")
    overlay.set_xlim(0, 1)
    overlay.set_ylim(0, 1)
    overlay.axis("off")

    title_a = 0.25 + 0.75 * subprogress(u, 0.0, 0.14)
    overlay.text(
        0.045, 0.858,
        "5. The RMSNorm Sphere: Gemma 4 Post-FFN Norm Invariance",
        color=TEXT, fontsize=17.5, fontweight="bold", ha="left", va="center", alpha=title_a,
    )
    overlay.text(
        0.045, 0.825,
        r"Normalization immediately after $W_{\mathrm{down}}$ cancels radial shrinkage identically while preserving angular error",
        color=MUTED, fontsize=11.3, ha="left", va="center", alpha=title_a,
    )

    # Left: 3D-styled RMSNorm Sphere Axes
    ax = fig.add_axes([0.045, 0.155, 0.515, 0.64])
    ax.set_aspect("equal")
    ax.set_xlim(-1.34, 1.44)
    ax.set_ylim(-1.22, 1.14)
    ax.set_facecolor(BG_PANEL)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(1.1)
    ax.set_xticks([])
    ax.set_yticks([])

    # Subtle grid
    for g in (-0.8, -0.4, 0.0, 0.4, 0.8):
        ax.axvline(g, color=GRID, lw=0.7, alpha=0.50, zorder=0)
        ax.axhline(g, color=GRID, lw=0.7, alpha=0.50, zorder=0)

    r_s = 0.74
    sphere_a = 0.25 + 0.75 * subprogress(u, 0.0, 0.22)

    # Glowing RMSNorm sphere + 3D wireframe equator & meridian
    th = np.linspace(0, 2 * math.pi, 140)
    fill_circ = Circle((0.0, 0.0), r_s, facecolor=MINT, edgecolor="none", alpha=0.055 * sphere_a, zorder=1)
    ax.add_patch(fill_circ)
    draw_glow_line(ax, r_s * np.cos(th), r_s * np.sin(th), color=MINT, lw=2.5, alpha=0.92 * sphere_a, zorder=3)
    # Equator & tilted meridian ellipses for 3D depth
    ax.plot(r_s * np.cos(th), 0.24 * r_s * np.sin(th), color=VIOLET, ls="--", lw=1.1, alpha=0.42 * sphere_a, zorder=2)
    ax.plot(0.28 * r_s * np.cos(th), r_s * np.sin(th), color=VIOLET, ls="--", lw=1.1, alpha=0.35 * sphere_a, zorder=2)
    ax.scatter([0.0], [0.0], color=TEXT, s=26, alpha=sphere_a, zorder=8)
    ax.text(-1.24, -1.10, "RMSNorm Sphere", color=MINT, fontsize=10.5, fontweight="bold", ha="left", va="bottom", alpha=sphere_a, zorder=7)

    # Vectors y and c*y along angle 24 deg
    deg0 = 24.0
    rad0 = math.radians(deg0)
    r_y = 1.15
    r_c = 0.45
    yx, yy = r_y * math.cos(rad0), r_y * math.sin(rad0)
    cx, cy = r_c * math.cos(rad0), r_c * math.sin(rad0)
    zx, zy = r_s * math.cos(rad0), r_s * math.sin(rad0)  # shared point on sphere

    vec_u = subprogress(u, 0.08, 0.26)
    if vec_u > 0.01:
        # Original vector y (CYAN, outside sphere)
        draw_glow_arrow(ax, 0.0, 0.0, yx * vec_u, yy * vec_u, color=CYAN, lw=2.6, head_scale=15.0, alpha=0.95, zorder=5)
        # Radially shrunk vector c*y (AMBER, inside sphere)
        draw_glow_arrow(ax, 0.0, 0.0, cx * vec_u, cy * vec_u, color=AMBER, lw=2.8, head_scale=14.5, alpha=0.98, zorder=6)
        if vec_u > 0.70:
            va = subprogress(vec_u, 0.70, 1.0)
            ax.text(yx + 0.03, yy + 0.03, r"$\mathbf{y}$", color=CYAN, fontsize=13.0, fontweight="bold", ha="left", va="bottom", alpha=va, zorder=9)
            ax.text(0.24, 0.01, r"$c\cdot\mathbf{y}$", color=AMBER, fontsize=12.0, fontweight="bold", ha="left", va="top", alpha=va, zorder=9)

    # Project BOTH y and c*y onto the EXACT SAME point z* on sphere
    proj_u = subprogress(u, 0.22, 0.46)
    if proj_u > 0.01:
        # Animated contracting/expanding projection highlights
        py_r = lerp(r_y, r_s, proj_u)
        pc_r = lerp(r_c, r_s, proj_u)
        ax.scatter([py_r * math.cos(rad0)], [py_r * math.sin(rad0)], color=CYAN, s=44, alpha=0.9, zorder=8)
        ax.scatter([pc_r * math.cos(rad0)], [pc_r * math.sin(rad0)], color=AMBER, s=44, alpha=0.9, zorder=8)
        if proj_u > 0.72:
            pa = subprogress(proj_u, 0.72, 1.0)
            # Pulsing ring at z*
            pulse_r = 0.065 + 0.045 * math.sin(u * 14.0) ** 2
            ax.add_patch(Circle((zx, zy), pulse_r, fill=False, ec=MINT, lw=1.8, alpha=0.65 * pa, zorder=7))
            ax.scatter([zx], [zy], color=MINT, edgecolors=WHITE, linewidths=1.2, s=85, alpha=pa, zorder=10)
            ax.text(
                -0.02, -0.92,
                "Exact same point!\n" + r"$\mathrm{RMSNorm}(c\mathbf{y}) = \mathrm{RMSNorm}(\mathbf{y})$",
                color=MINT, fontsize=9.6, fontweight="bold", ha="left", va="center", alpha=pa,
                bbox={"boxstyle": "round,pad=0.22", "facecolor": BG_CARD, "edgecolor": MINT, "lw": 1.0, "alpha": 0.94 * pa},
                zorder=9,
            )
            ax.annotate(
                "", xy=(zx + 0.01, zy - 0.05), xytext=(0.72, -0.78),
                arrowprops={"arrowstyle": "->", "color": MINT, "lw": 1.5, "connectionstyle": "arc3,rad=0.20", "alpha": 0.90 * pa},
                zorder=8,
            )

    # Angularly tilted vector (ROSE) lands at a DIFFERENT point on sphere
    tilt_u = subprogress(u, 0.36, 0.64)
    if tilt_u > 0.01:
        deg1 = 70.0
        rad1 = math.radians(deg1)
        r_t = 1.02
        tx, ty = r_t * math.cos(rad1), r_t * math.sin(rad1)
        wx, wy = r_s * math.cos(rad1), r_s * math.sin(rad1)

        vec_t_p = subprogress(tilt_u, 0.0, 0.55)
        draw_glow_arrow(ax, 0.0, 0.0, tx * vec_t_p, ty * vec_t_p, color=ROSE, lw=2.6, head_scale=15.0, alpha=0.95, zorder=5)
        if vec_t_p > 0.70:
            ax.text(tx + 0.03, ty + 0.01, r"$\mathbf{y}_{\mathrm{tilt}}$", color=ROSE, fontsize=12.5, fontweight="bold",
                    ha="left", va="bottom", alpha=subprogress(vec_t_p, 0.70, 1.0), zorder=9)

        proj_t_p = subprogress(tilt_u, 0.40, 0.92)
        if proj_t_p > 0.02:
            cur_rt = lerp(r_t, r_s, proj_t_p)
            ax.scatter([cur_rt * math.cos(rad1)], [cur_rt * math.sin(rad1)], color=ROSE, s=50, zorder=8)
            if proj_t_p > 0.65:
                ta = subprogress(proj_t_p, 0.65, 1.0)
                ax.scatter([wx], [wy], color=ROSE, edgecolors=WHITE, linewidths=1.2, s=82, alpha=ta, zorder=10)
                # Geodesic arc along sphere separating z* and z'
                _draw_arc(ax, r_s, deg0, deg1, color=ROSE, lw=3.5, alpha=0.95 * ta, zorder=8)
                mid_rad = math.radians(0.5 * (deg0 + deg1))
                ax.text(0.51 * math.cos(mid_rad), 0.51 * math.sin(mid_rad), r"$\theta$",
                        color=ROSE, fontsize=13.5, fontweight="bold", ha="center", va="center", alpha=ta, zorder=9)
                ax.text(
                    -0.16, 0.84,
                    "Different point!\nDirection error survives",
                    color=ROSE, fontsize=9.8, fontweight="bold", ha="right", va="center", alpha=ta,
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": BG_CARD, "edgecolor": ROSE, "lw": 1.0, "alpha": 0.92 * ta},
                    zorder=9,
                )

    # Right Top Card: Gemma 4 Architecture Block
    arch_a = subprogress(u, 0.12, 0.34)
    if arch_a > 0.02:
        draw_card(overlay, 0.585, 0.525, 0.375, 0.270, fc=BG_CARD, ec=VIOLET, lw=1.5, alpha=0.95 * arch_a)
        overlay.text(0.608, 0.758, "Gemma 4 Post-FFN Architecture", color=VIOLET, fontsize=13.5, fontweight="bold", va="center", alpha=arch_a)

        # Mini pipeline blocks: W_down -> post_feedforward_layernorm -> + x
        draw_card(overlay, 0.608, 0.658, 0.088, 0.060, fc=BG_PANEL, ec=CYAN, lw=1.2, alpha=arch_a, radius=0.008, zorder=4)
        overlay.text(0.652, 0.688, r"$W_{\mathrm{down}}\mathbf{h}$", color=CYAN, fontsize=10.5, fontweight="bold", ha="center", va="center", alpha=arch_a, zorder=5)

        draw_glow_arrow(overlay, 0.699, 0.688, 0.725, 0.688, color=TEXT, lw=1.6, head_scale=10.0, alpha=arch_a, zorder=5)

        draw_card(overlay, 0.728, 0.658, 0.148, 0.060, fc="#16142A", ec=MINT, lw=1.3, alpha=arch_a, radius=0.008, zorder=4)
        overlay.text(0.802, 0.688, "post_ffn_norm", color=MINT, fontsize=10.2, fontweight="bold", ha="center", va="center", alpha=arch_a, zorder=5)

        draw_glow_arrow(overlay, 0.879, 0.688, 0.903, 0.688, color=TEXT, lw=1.6, head_scale=10.0, alpha=arch_a, zorder=5)

        draw_card(overlay, 0.905, 0.658, 0.036, 0.060, fc=BG_PANEL, ec=BORDER, lw=1.1, alpha=arch_a, radius=0.008, zorder=4)
        overlay.text(0.923, 0.688, "+x", color=TEXT, fontsize=10.2, fontweight="bold", ha="center", va="center", alpha=arch_a, zorder=5)

        overlay.text(
            0.772, 0.606,
            r"$\mathrm{RMSNorm}(\mathbf{y}) = \frac{\mathbf{y}}{\mathrm{RMS}(\mathbf{y}) + \varepsilon} \odot \gamma$",
            color=TEXT, fontsize=12.6, ha="center", va="center", alpha=arch_a,
        )
        overlay.text(
            0.772, 0.553,
            r"Scale factor $c > 0$ cancels identically (up to $\varepsilon$)",
            color=MUTED, fontsize=9.8, ha="center", va="center", alpha=arch_a,
        )

    # Right Bottom Card: Blind 4/4 Confirmation Table
    conf_a = subprogress(u, 0.34, 0.54)
    if conf_a > 0.02:
        draw_card(overlay, 0.585, 0.155, 0.375, 0.340, fc=BG_CARD, ec=MINT, lw=1.6, alpha=0.95 * conf_a)
        overlay.text(0.608, 0.458, "Blind Prediction Confirmed: 4 / 4", color=MINT, fontsize=13.8, fontweight="bold", va="center", alpha=conf_a)
        overlay.text(0.608, 0.418, "Global Isotropic Shrink / Native ΔNLL at 90% pruning", color=MUTED, fontsize=9.8, va="center", alpha=conf_a)

        for idx, (mname, val) in enumerate(GEMMA4_BLIND_ISO):
            row_a = subprogress(u, 0.42 + idx * 0.05, 0.54 + idx * 0.05)
            if row_a <= 0.01:
                continue
            yy_row = 0.365 - idx * 0.044
            draw_card(overlay, 0.608, yy_row - 0.016, 0.330, 0.034, fc=BG_PANEL, ec=BORDER, lw=0.8, alpha=0.9 * row_a, radius=0.006, zorder=4)
            overlay.text(0.620, yy_row + 0.001, mname, color=TEXT, fontsize=10.4, fontweight="bold", va="center", ha="left", alpha=row_a, zorder=5)
            overlay.text(0.840, yy_row + 0.001, f"{val:+.4f}×", color=MINT, fontsize=10.8, fontweight="bold", va="center", ha="right", alpha=row_a, zorder=5)
            overlay.text(0.925, yy_row + 0.001, "≈ 0", color=MUTED, fontsize=9.8, va="center", ha="right", alpha=row_a, zorder=5)

        take_a = subprogress(u, 0.64, 0.82)
        overlay.text(
            0.772, 0.180,
            "Direction writes the residual — norms wash out.",
            color=MINT, fontsize=10.8, fontweight="bold", ha="center", va="center", alpha=take_a,
        )


# ---------------------------------------------------------------------------
# Episode Assembly
# ---------------------------------------------------------------------------

def build_scenes() -> list[Scene]:
    return [
        Scene(
            name="The Universal U-Shaped Depth Profile",
            narration=(
                "Across dense and MoE models, basis privilege forms a U-shape across depth: "
                "high early and late, plunging near unity in the middle third. What causes loss there?"
            ),
            caption="Basis privilege plunges in the middle third across all 11 Qwen3 & OLMoE models — what error drives loss there?",
            render_fn=render_scene_1,
            pad_after=0.70,
            min_duration=8.5,
        ),
        Scene(
            name="Polar Geometry of Pruning Error",
            narration=(
                "Take one write vector, y. Zeroing ninety percent of small neurons yields y pruned—"
                "splitting into radial norm shrinkage and an angular tilt theta."
            ),
            caption="90% neuron pruning splits into two orthogonal polar errors: radial norm shrinkage and angular tilt θ.",
            render_fn=render_scene_2,
            pad_after=0.70,
            min_duration=9.0,
        ),
        Scene(
            name="Two Surgical Interventions",
            narration=(
                "Two interventions separate them. Left: Rescaled Native restores the full norm for pure angular error. "
                "Right: Isotropic Shrink scales along y for pure radial shrinkage."
            ),
            caption="Two surgical counterfactuals isolate pure angular distortion (left) vs. pure radial shrinkage (right).",
            render_fn=render_scene_3,
            pad_after=0.75,
            min_duration=9.5,
        ),
        Scene(
            name="Angular Distortion Drives Loss (14/14)",
            narration=(
                "Across all fourteen tested models, Rescaled Native preserves eighty-nine to one hundred seven percent of middle-band loss. "
                "Pure radial shrinkage explains far less on Qwen3 and OLMoE, and collapses to zero across Gemma 4."
            ),
            caption="Angular distortion drives 89–107% of middle-band loss across 14/14 models; radial shrinkage vanishes on Gemma 4.",
            render_fn=render_scene_4,
            pad_after=0.80,
            min_duration=10.0,
        ),
        Scene(
            name="The RMSNorm Sphere",
            narration=(
                "Gemma 4 places post-feedforward RMSNorm right after W down, mapping writes onto a sphere. "
                "Radial shrinkage lands on the same point, confirming our blind prediction four for four."
            ),
            caption="Post-FFN RMSNorm projects c·y onto the same point on the sphere — confirming blind radial invariance 4/4.",
            render_fn=render_scene_5,
            pad_after=0.70,
            min_duration=10.0,
        ),
    ]


def main() -> int:
    out_mp4 = VIDEOS_DIR / "ep04_angular_vs_radial.mp4"
    contact_png = VIDEOS_DIR / "contact_ep04.png"
    stats = render_episode(
        out_mp4=out_mp4,
        ep_tag="EP 04",
        ep_title="DIRECTION VS. LENGTH · Angular Distortion & Post-FFN Norm Invariance",
        scenes=build_scenes(),
        contact_sheet_png=contact_png,
    )
    print(stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
