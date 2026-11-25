"""Episode 3 of the SCALEREGIME video series:
EP 03 · THE SUBSPACE FLIP — Depth Compounding & SVD vs. Neurons at 60+ Layers.

Renders 1920x1080 @ 30fps H.264/AAC video with beat-synced Daniel voiceover and
generates a 6-frame visual inspection contact sheet.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from engine import (  # noqa: E402
    AMBER,
    BG,
    BG_CARD,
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
    ease_out,
    lerp as _raw_lerp,
    render_episode,
    subprogress as _raw_subprogress,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def subprogress(t: float, t0: float, t1: float) -> float:
    """Clamped quintic subprogress in [0.0, 1.0] safe for Matplotlib alpha."""
    return clamp01(_raw_subprogress(t, t0, t1))


def lerp(a: float, b: float, u: float) -> float:
    return _raw_lerp(a, b, clamp01(u))

def _stage_axes(fig: plt.Figure) -> plt.Axes:
    """Create a full-frame [0,1]x[0,1] overlay axes for stage layout and annotations."""
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none", zorder=2)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    return ax


def _style_plot_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Apply uniform dark scientific styling inside cards."""
    ax.set_facecolor("#0A101C")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(BORDER)
        ax.spines[spine].set_linewidth(1.1)
    ax.tick_params(colors=MUTED, labelsize=10.2, length=4, width=0.9)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.75, alpha=0.8)
    ax.set_axisbelow(True)


def _draw_banner(stage: plt.Axes, title: str, subtitle: str, alpha: float = 1.0) -> None:
    """Draw clean stage banner strictly inside [0.825, 0.890]."""
    alpha = clamp01(alpha)
    stage.text(
        0.040, 0.866, title,
        color=TEXT, fontsize=15.5, fontweight="bold",
        ha="left", va="center", alpha=alpha,
    )
    stage.text(
        0.040, 0.834, subtitle,
        color=MUTED, fontsize=11.0,
        ha="left", va="center", alpha=alpha,
    )


def _draw_pill(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    color: str,
    fc: str = "#0C1524",
    ec: str | None = None,
    fontsize: float = 10.2,
    ha: str = "center",
    va: str = "center",
    alpha: float = 1.0,
    zorder: int = 12,
    bold: bool = True,
) -> None:
    """Render readable badge text with a clean rounded dark backing."""
    alpha = clamp01(alpha)
    ax.text(
        x, y, text,
        color=color,
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        ha=ha, va=va, alpha=alpha, zorder=zorder,
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor=fc,
            edgecolor=ec if ec is not None else color,
            linewidth=1.0,
            alpha=clamp01(0.92 * alpha),
        ),
    )


def _calibrated_spectrum(target_ratio: float, n: int = 260) -> tuple[np.ndarray, np.ndarray]:
    """Build a normalized monotone eigenvalue profile with exact Roy-Vetterli rank ratio."""
    x = np.linspace(0.0, 1.0, n)
    if target_ratio < 0.02:
        lam = np.exp(-x * 380.0) + 0.0005 * np.exp(-x * 10.0)
        return x, lam / lam[0]

    lo, hi = 0.1, 40.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        lam = np.exp(-mid * x)
        p = lam / lam.sum()
        r_norm = math.exp(float(-np.sum(p * np.log(p + 1e-18)))) / n
        if r_norm > target_ratio:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    lam = np.exp(-k * x)
    return x, lam / lam[0]


_SPEC_X, _SPEC_GEMMA31B = _calibrated_spectrum(0.003, n=260)
_, _SPEC_QWEN32B = _calibrated_spectrum(0.182, n=260)
_, _SPEC_MOE_30B = _calibrated_spectrum(0.300, n=260)
_, _SPEC_MOE_OLMOE = _calibrated_spectrum(0.372, n=260)


# ---------------------------------------------------------------------------
# Scene 1 — The Non-Monotonic Rebound
# ---------------------------------------------------------------------------

def render_scene1(fig: plt.Figure, u: float, _gu: float) -> None:
    stage = _stage_axes(fig)
    a_intro = lerp(0.55, 1.0, subprogress(u, 0.0, 0.10))
    _draw_banner(
        stage,
        "The Non-Monotonic Rebound at 60+ Layers",
        r"90% dynamic native neuron pruning loss ($\mathrm{Rel}\Delta\mathrm{NLL}$): smooth drop with scale, then sharp reversal",
        alpha=a_intro,
    )

    draw_card(stage, 0.040, 0.140, 0.570, 0.668, fc=BG_CARD, ec=BORDER, alpha=0.96 * a_intro)
    draw_card(stage, 0.628, 0.140, 0.332, 0.668, fc=BG_CARD, ec=BORDER, alpha=0.96 * a_intro)

    stage.text(0.058, 0.782, "Qwen3 Dense Ladder", color=CYAN, fontsize=13.0, fontweight="bold", va="center", alpha=a_intro)
    stage.text(0.592, 0.782, r"$28\mathrm{L} \rightarrow 64\mathrm{L}$", color=MUTED, fontsize=10.5, ha="right", va="center", alpha=a_intro)

    stage.text(0.646, 0.782, "Gemma 4 Replication", color=VIOLET, fontsize=13.0, fontweight="bold", va="center", alpha=a_intro)
    stage.text(0.942, 0.782, r"$42\mathrm{L} \rightarrow 60\mathrm{L}$", color=MUTED, fontsize=10.5, ha="right", va="center", alpha=a_intro)

    # Left axes: Qwen3 Dense
    ax_q = fig.add_axes([0.098, 0.215, 0.492, 0.525], zorder=4)
    _style_plot_axes(ax_q, grid_axis="y")
    qx = np.arange(6, dtype=float)
    qy = np.array([43.0, 33.4, 28.0, 23.4, 13.7, 29.1])
    q_labels = ["0.6B\n(28L)", "1.7B\n(28L)", "4B\n(36L)", "8B\n(36L)", "14B\n(40L)", "32B\n(64L)"]
    q_naive = np.array([42.6, 35.2, 28.6, 22.8, 16.5, 11.4])

    ax_q.set_xlim(-0.45, 5.55)
    ax_q.set_ylim(0.0, 52.0)
    ax_q.set_xticks(qx)
    ax_q.set_xticklabels(q_labels, fontsize=9.8)
    ax_q.set_ylabel("Pruning Loss Increase (%)", color=MUTED, fontsize=10.5)

    u_naive = subprogress(u, 0.03, 0.22)
    if u_naive > 0.0:
        n_pts = max(2, int(round(u_naive * 60)))
        xs_n = np.linspace(0.0, 5.0 * u_naive, n_pts)
        ys_n = np.interp(xs_n, qx, q_naive)
        ax_q.plot(xs_n, ys_n, "--", color=DIM, lw=1.6, alpha=0.85, zorder=3)
        if u_naive > 0.85:
            ax_q.text(4.85, 8.2, "Naive power-law\nexpectation (~11%)", color=DIM, fontsize=9.0, ha="right", va="top")

    u_drop = subprogress(u, 0.06, 0.48)
    seg_pos = u_drop * 4.0
    for i in range(5):
        if seg_pos >= i:
            ax_q.scatter([qx[i]], [qy[i]], s=70, color=CYAN, edgecolor=BG, linewidth=1.4, zorder=7)
            dy, va = (2.2, "bottom") if i < 4 else (-2.6, "top")
            dx = 0.0 if i < 4 else -0.08
            ax_q.text(
                qx[i] + dx, qy[i] + dy, f"{qy[i]:.1f}%",
                color=CYAN, fontsize=10.2, fontweight="bold", ha="center", va=va, zorder=8,
            )
        if i < 4 and seg_pos > i:
            f = clamp01(seg_pos - i)
            draw_glow_line(
                ax_q,
                [qx[i], lerp(qx[i], qx[i + 1], f)],
                [qy[i], lerp(qy[i], qy[i + 1], f)],
                color=CYAN, lw=2.8, zorder=6,
            )

    u_reb = subprogress(u, 0.46, 0.74)
    if u_reb > 0.0:
        xr = lerp(qx[4], qx[5], u_reb)
        yr = lerp(qy[4], qy[5], u_reb)
        draw_glow_line(ax_q, [qx[4], xr], [qy[4], yr], color=ROSE, lw=3.2, zorder=8)
        if u_reb > 0.90:
            a_end = subprogress(u_reb, 0.90, 1.0)
            ax_q.scatter([qx[5]], [qy[5]], s=240, facecolors="none", edgecolors=ROSE, linewidths=1.8, alpha=0.45 * a_end, zorder=8)
            ax_q.scatter([qx[5]], [qy[5]], s=92, color=ROSE, edgecolor=WHITE, linewidth=1.3, alpha=a_end, zorder=9)
            draw_glow_arrow(ax_q, 5.0, q_naive[5] + 1.2, 5.0, qy[5] - 1.8, color=ROSE, lw=1.7, head_scale=12.0, alpha=0.85 * a_end, zorder=6)
            _draw_pill(
                ax_q, 4.70, 41.2, "32B (64L): 29.1%\n+2.1× rebound!",
                color=ROSE, fc="#190E18", ec=ROSE, fontsize=10.2, alpha=a_end, zorder=11,
            )
            ax_q.plot([4.82, 5.0], [36.3, 30.8], color=ROSE, lw=1.1, alpha=0.7 * a_end, zorder=7)

    # Right axes: Gemma 4 replication
    ax_g = fig.add_axes([0.684, 0.215, 0.256, 0.525], zorder=4)
    _style_plot_axes(ax_g, grid_axis="y")
    gx = np.array([0.35, 1.35])
    gy = np.array([11.8, 43.4])
    ax_g.set_xlim(-0.15, 1.85)
    ax_g.set_ylim(0.0, 52.0)
    ax_g.set_xticks(gx)
    ax_g.set_xticklabels(["E4B\n(42L)", "31B\n(60L)"], fontsize=10.2)
    ax_g.set_yticklabels([])

    u_g = subprogress(u, 0.62, 0.92)
    if u_g > 0.0:
        a_g0 = subprogress(u_g, 0.0, 0.25)
        ax_g.scatter([gx[0]], [gy[0]], s=82, color=VIOLET, edgecolor=BG, linewidth=1.3, alpha=a_g0, zorder=8)
        ax_g.text(gx[0], gy[0] - 2.6, "11.8%", color=VIOLET, fontsize=10.5, fontweight="bold", ha="center", va="top", alpha=a_g0)

        u_gline = subprogress(u_g, 0.20, 0.80)
        if u_gline > 0.0:
            draw_glow_line(
                ax_g,
                [gx[0], lerp(gx[0], gx[1], u_gline)],
                [gy[0], lerp(gy[0], gy[1], u_gline)],
                color=VIOLET, lw=3.2, zorder=7,
            )
        if u_g > 0.72:
            a_g1 = subprogress(u_g, 0.72, 1.0)
            ax_g.scatter([gx[1]], [gy[1]], s=240, facecolors="none", edgecolors=ROSE, linewidths=1.8, alpha=0.45 * a_g1, zorder=8)
            ax_g.scatter([gx[1]], [gy[1]], s=92, color=ROSE, edgecolor=WHITE, linewidth=1.3, alpha=a_g1, zorder=9)
            ax_g.text(gx[1] - 0.06, gy[1] + 2.4, "43.4%", color=ROSE, fontsize=11.0, fontweight="bold", ha="center", va="bottom", alpha=a_g1)
            _draw_pill(
                ax_g, 0.42, 34.0, "Exact repeat\nat 60 layers\n(+3.7× jump)",
                color=VIOLET, fc="#151026", ec=VIOLET, fontsize=9.8, alpha=a_g1, zorder=11,
            )


# ---------------------------------------------------------------------------
# Scene 2 — Why Depth Compounds (d / L)
# ---------------------------------------------------------------------------

def render_scene2(fig: plt.Figure, u: float, _gu: float) -> None:
    stage = _stage_axes(fig)
    a_intro = lerp(0.55, 1.0, subprogress(u, 0.0, 0.10))
    _draw_banner(
        stage,
        "Why Depth Compounds: Residual Width-to-Depth (d / L)",
        r"Per-layer write errors accumulate multiplicatively across sequential layers: error grows as $(1 + \varepsilon)^L$",
        alpha=a_intro,
    )

    draw_card(stage, 0.040, 0.140, 0.535, 0.668, fc=BG_CARD, ec=BORDER, alpha=0.96 * a_intro)
    stage.text(0.058, 0.782, "Perturbation Trajectory Across Depth", color=TEXT, fontsize=13.0, fontweight="bold", va="center", alpha=a_intro)
    stage.text(0.557, 0.782, "Same width, deeper stack", color=MUTED, fontsize=10.0, ha="right", va="center", alpha=a_intro)

    draw_card(stage, 0.595, 0.488, 0.365, 0.320, fc=BG_CARD, ec=BORDER, alpha=0.96 * a_intro)
    stage.text(0.613, 0.780, "Aspect Ratio Drops: d / L", color=AMBER, fontsize=12.6, fontweight="bold", va="center", alpha=a_intro)
    stage.text(0.613, 0.746, "Both models have d = 5,120; 32B stacks 64 layers", color=MUTED, fontsize=9.8, va="center", alpha=a_intro)

    draw_card(stage, 0.595, 0.140, 0.365, 0.326, fc=BG_CARD, ec=BORDER, alpha=0.96 * a_intro)
    stage.text(0.613, 0.438, "Scaling Fit Improves with ln(d / L)", color=MINT, fontsize=12.6, fontweight="bold", va="center", alpha=a_intro)
    stage.text(0.613, 0.404, r"$\ln(\mathrm{Rel}\Delta\mathrm{NLL}) \sim \ln d_{\mathrm{tot}}, \ln(E/K) + \beta_3 \ln(d/L)$", color=MUTED, fontsize=9.8, va="center", alpha=a_intro)

    # Top track: 28-layer stack
    ax_28 = fig.add_axes([0.062, 0.495, 0.492, 0.245], zorder=4)
    ax_28.set_facecolor("#0A101C")
    for s in ax_28.spines.values():
        s.set_color("#1B283E")
        s.set_linewidth(1.0)
    ax_28.set_xlim(-1.5, 67.5)
    ax_28.set_ylim(-1.15, 1.35)
    ax_28.set_xticks([])
    ax_28.set_yticks([])

    for ell in range(1, 29):
        ax_28.plot([ell, ell], [-0.95, 0.95], color="#17243A", lw=1.0, zorder=1)
    ax_28.axhline(0.0, color=BORDER, lw=0.9, zorder=2)
    ax_28.text(0.5, 1.12, "28-Layer Stack (L = 28)", color=CYAN, fontsize=10.6, fontweight="bold", va="center")

    # Bottom track: 64-layer stack
    ax_64 = fig.add_axes([0.062, 0.175, 0.492, 0.285], zorder=4)
    ax_64.set_facecolor("#0A101C")
    for s in ax_64.spines.values():
        s.set_color("#1B283E")
        s.set_linewidth(1.0)
    ax_64.set_xlim(-1.5, 67.5)
    ax_64.set_ylim(-1.45, 1.65)
    ax_64.set_xticks([0, 28, 40, 64])
    ax_64.set_xticklabels(["0", "L=28", "L=40\n(14B)", "L=64\n(32B)"], fontsize=9.3, color=MUTED)
    ax_64.set_yticks([])

    for ell in range(1, 65):
        ax_64.plot([ell, ell], [-1.25, 1.25], color="#17243A", lw=0.85, zorder=1)
    ax_64.axvline(28, color=CYAN, ls=":", lw=1.1, alpha=0.55, zorder=2)
    ax_64.axvline(40, color=MUTED, ls=":", lw=1.0, alpha=0.45, zorder=2)
    ax_64.axhline(0.0, color=BORDER, lw=0.9, zorder=2)
    ax_64.text(0.5, 1.38, "64-Layer Stack (L = 64)", color=ROSE, fontsize=10.6, fontweight="bold", va="center")

    u_wave = subprogress(u, 0.05, 0.56)
    eps = 0.034
    base_28 = (1.0 + eps) ** 28 - 1.0

    def _env(l_arr: np.ndarray) -> np.ndarray:
        return 0.12 + 0.34 * (((1.0 + eps) ** l_arr - 1.0) / base_28)

    if u_wave > 0.0:
        cur_l64 = 64.0 * u_wave
        cur_l28 = min(28.0, cur_l64)

        l28 = np.linspace(0.0, cur_l28, max(2, int(cur_l28 * 6)))
        env28 = _env(l28)
        traj28 = env28 * np.sin(0.55 * l28)
        ax_28.fill_between(l28, -env28, env28, color=CYAN, alpha=0.14, zorder=3)
        ax_28.plot(l28, env28, "--", color=CYAN, lw=1.1, alpha=0.55, zorder=4)
        ax_28.plot(l28, -env28, "--", color=CYAN, lw=1.1, alpha=0.55, zorder=4)
        draw_glow_line(ax_28, l28, traj28, color=CYAN, lw=2.3, zorder=6)
        ax_28.scatter([l28[-1]], [traj28[-1]], s=54, color=WHITE, edgecolor=CYAN, linewidth=1.6, zorder=8)
        if cur_l28 >= 27.5:
            _draw_pill(
                ax_28, 46.5, 0.0,
                "L = 28: Bounded error\n" + r"($(1+\varepsilon)^{28}$ stays compact)",
                color=CYAN, fc="#0B1828", ec=CYAN, fontsize=9.6, zorder=10,
            )

        l64 = np.linspace(0.0, cur_l64, max(2, int(cur_l64 * 6)))
        env64 = _env(l64)
        traj64 = env64 * np.sin(0.55 * l64)
        ax_64.fill_between(l64, -env64, env64, color=ROSE, alpha=0.15, zorder=3)
        ax_64.plot(l64, env64, "--", color=ROSE, lw=1.1, alpha=0.55, zorder=4)
        ax_64.plot(l64, -env64, "--", color=ROSE, lw=1.1, alpha=0.55, zorder=4)
        draw_glow_line(ax_64, l64, traj64, color=ROSE, lw=2.4, zorder=6)
        ax_64.scatter([l64[-1]], [traj64[-1]], s=54, color=WHITE, edgecolor=ROSE, linewidth=1.6, zorder=8)
        if u_wave > 0.78:
            a_msg = subprogress(u_wave, 0.78, 1.0)
            _draw_pill(
                ax_64, 21.0, 0.92,
                "Compounds multiplicatively\n" + r"$(1 + \varepsilon)^{64}$ amplifies drift!",
                color=ROSE, fc="#1B0E18", ec=ROSE, fontsize=9.6, alpha=a_msg, zorder=10,
            )

    # Top-right axes: d/L drop
    ax_dl = fig.add_axes([0.695, 0.515, 0.245, 0.205], zorder=4)
    _style_plot_axes(ax_dl, grid_axis="x")
    ax_dl.set_xlim(0.0, 160.0)
    ax_dl.set_ylim(-0.55, 1.55)
    ax_dl.set_yticks([1.0, 0.0])
    ax_dl.set_yticklabels(["14B\n(40L)", "32B\n(64L)"], fontsize=9.8, fontweight="bold")
    ax_dl.set_xticks([0, 40, 80, 128])

    u_dl = subprogress(u, 0.42, 0.74)
    if u_dl > 0.0:
        w14 = 128.0 * ease_out(clamp01(u_dl * 1.35))
        w32 = 80.0 * ease_out(clamp01((u_dl - 0.15) * 1.35))
        ax_dl.barh([1.0], [w14], height=0.52, color=CYAN, alpha=0.90, edgecolor=CYAN, zorder=4)
        ax_dl.barh([0.0], [w32], height=0.52, color=ROSE, alpha=0.90, edgecolor=ROSE, zorder=4)
        if u_dl > 0.45:
            ax_dl.text(w14 + 3.5, 1.0, "128", color=CYAN, fontsize=11.0, fontweight="bold", va="center")
        if u_dl > 0.65:
            ax_dl.text(w32 + 3.5, 0.0, "80  (-37.5%)", color=ROSE, fontsize=10.5, fontweight="bold", va="center")
        if u_dl > 0.80:
            draw_glow_arrow(ax_dl, 128.0, 0.70, 82.0, 0.30, color=AMBER, lw=1.8, head_scale=11.0, alpha=subprogress(u_dl, 0.80, 1.0), zorder=7)

    # Bottom-right axes: R^2 jump
    ax_r2 = fig.add_axes([0.695, 0.210, 0.245, 0.165], zorder=4)
    _style_plot_axes(ax_r2, grid_axis="x")
    ax_r2.set_xlim(0.0, 1.15)
    ax_r2.set_ylim(-0.55, 1.55)
    ax_r2.set_yticks([1.0, 0.0])
    ax_r2.set_yticklabels(["Without\nd / L", "With\nln(d / L)"], fontsize=9.6, fontweight="bold")
    ax_r2.set_xticks([0.0, 0.4, 0.8, 1.0])

    u_r2 = subprogress(u, 0.66, 0.94)
    if u_r2 > 0.0:
        r_old = 0.79 * ease_out(clamp01(u_r2 * 1.4))
        r_new = 0.92 * ease_out(clamp01((u_r2 - 0.15) * 1.4))
        ax_r2.barh([1.0], [r_old], height=0.52, color=AMBER, alpha=0.82, zorder=4)
        ax_r2.barh([0.0], [r_new], height=0.52, color=MINT, alpha=0.92, zorder=4)
        if u_r2 > 0.45:
            ax_r2.text(r_old + 0.025, 1.0, "R² = 0.79", color=AMBER, fontsize=10.2, fontweight="bold", va="center")
        if u_r2 > 0.65:
            ax_r2.text(r_new + 0.025, 0.0, "R² = 0.92", color=MINT, fontsize=10.5, fontweight="bold", va="center")
        if u_r2 > 0.80:
            stage.text(
                0.778, 0.160, r"32B log-residual drops $+0.40 \rightarrow +0.08$",
                color=MINT, fontsize=9.5, fontweight="bold", ha="center", va="center",
                alpha=subprogress(u_r2, 0.80, 1.0),
            )


# ---------------------------------------------------------------------------
# Scene 3 — Sparse Neurons vs. Fixed SVD Subspace
# ---------------------------------------------------------------------------

def render_scene3(fig: plt.Figure, u: float, _gu: float) -> None:
    stage = _stage_axes(fig)
    a_intro = lerp(0.55, 1.0, subprogress(u, 0.0, 0.10))
    _draw_banner(
        stage,
        "Sparse Dynamic Neurons vs. Fixed SVD Subspace",
        "Two fundamentally different 90%-pruning bases for linear down-projection writes",
        alpha=a_intro,
    )
    _draw_pill(
        stage, 0.955, 0.858, r"$\Delta x = W_{\mathrm{down}} h, \quad W_{\mathrm{down}} = U \Sigma V^\top$",
        color=MINT, fc="#0D1924", ec=MINT, fontsize=11.5, ha="right", alpha=a_intro,
    )

    draw_card(stage, 0.040, 0.140, 0.445, 0.668, fc=BG_CARD, ec=BORDER, alpha=0.96 * a_intro)
    draw_card(stage, 0.515, 0.140, 0.445, 0.668, fc=BG_CARD, ec=BORDER, alpha=0.96 * a_intro)

    stage.text(0.058, 0.782, "Dynamic Native Neurons", color=CYAN, fontsize=13.0, fontweight="bold", va="center", alpha=a_intro)
    stage.text(0.467, 0.782, "Per-token top-k", color=CYAN, fontsize=10.2, ha="right", va="center", alpha=a_intro)

    stage.text(0.533, 0.782, "Fixed SVD Subspace", color=MINT, fontsize=13.0, fontweight="bold", va="center", alpha=a_intro)
    stage.text(0.942, 0.782, r"Static top $V_k^\top$", color=MINT, fontsize=10.2, ha="right", va="center", alpha=a_intro)

    # Left 2D geometry
    ax_nat = fig.add_axes([0.058, 0.215, 0.409, 0.535], zorder=4)
    ax_nat.set_facecolor("#0A101C")
    ax_nat.set_aspect("equal")
    ax_nat.set_xlim(-1.45, 1.45)
    ax_nat.set_ylim(-1.18, 1.18)
    ax_nat.axis("off")

    ax_nat.plot([-1.32, 1.32], [0.0, 0.0], color=BORDER, lw=1.3, zorder=2)
    ax_nat.plot([0.0, 0.0], [-1.05, 1.05], color=BORDER, lw=1.3, zorder=2)
    ax_nat.text(1.34, 0.04, r"$e_1$", color=MUTED, fontsize=10.5, ha="left", va="bottom")
    ax_nat.text(0.05, 1.06, r"$e_2$", color=MUTED, fontsize=10.5, ha="left", va="bottom")

    tokens = [
        ("Token 1", np.array([1.05, 0.36]), 0),
        ("Token 2", np.array([0.34, 0.94]), 1),
        ("Token 3", np.array([-0.98, 0.40]), 0),
    ]
    for _, vec_bg, _ in tokens:
        ax_nat.scatter([vec_bg[0]], [vec_bg[1]], s=36, color=DIM, alpha=0.45, zorder=3)

    cyc = clamp01((u - 0.06) / 0.86) * 2.999
    t_idx = int(cyc)
    t_local = cyc - t_idx
    tname, vec, axis_id = tokens[t_idx]
    a_tok = clamp01(min(t_local / 0.22, (1.0 - t_local) / 0.14 if t_idx < 2 else 1.0))

    if axis_id == 0:
        draw_glow_line(ax_nat, [-1.32, 1.32], [0.0, 0.0], color=CYAN, lw=2.8, alpha=0.85 * a_tok, zorder=4)
        kept = np.array([vec[0], 0.0])
        axis_lbl = r"keeps axis $e_1$"
    else:
        draw_glow_line(ax_nat, [0.0, 0.0], [-1.05, 1.05], color=CYAN, lw=2.8, alpha=0.85 * a_tok, zorder=4)
        kept = np.array([0.0, vec[1]])
        axis_lbl = r"switches to axis $e_2$"

    draw_glow_arrow(ax_nat, 0.0, 0.0, vec[0], vec[1], color=WHITE, lw=2.4, head_scale=13.0, alpha=a_tok, zorder=7)
    draw_glow_arrow(ax_nat, 0.0, 0.0, kept[0], kept[1], color=CYAN, lw=3.0, head_scale=14.0, alpha=a_tok, zorder=8)
    ax_nat.plot([vec[0], kept[0]], [vec[1], kept[1]], "--", color=ROSE, lw=1.7, alpha=0.9 * a_tok, zorder=6)
    ax_nat.scatter([vec[0]], [vec[1]], s=56, color=AMBER, edgecolor=WHITE, linewidth=1.0, alpha=a_tok, zorder=9)
    ax_nat.text(
        vec[0] + (0.08 if vec[0] >= 0 else -0.08), vec[1] + 0.06, r"$h$",
        color=WHITE, fontsize=11.0, fontweight="bold",
        ha="left" if vec[0] >= 0 else "right", alpha=a_tok,
    )
    ax_nat.text(0.5 * (vec[0] + kept[0]) + 0.06, 0.5 * (vec[1] + kept[1]), "dropped", color=ROSE, fontsize=8.8, fontweight="bold", alpha=a_tok)

    _draw_pill(ax_nat, -1.36, 1.02, f"{tname}: {axis_lbl}", color=CYAN, fc="#0B1828", ec=CYAN, fontsize=9.8, ha="left", alpha=a_tok)
    stage.text(0.262, 0.174, "Subset switches per token · ignores shared operator geometry", color=MUTED, fontsize=10.0, ha="center", va="center")

    # Right 2D geometry: Fixed SVD Subspace Ellipse
    ax_svd = fig.add_axes([0.533, 0.215, 0.409, 0.535], zorder=4)
    ax_svd.set_facecolor("#0A101C")
    ax_svd.set_aspect("equal")
    ax_svd.set_xlim(-1.45, 1.45)
    ax_svd.set_ylim(-1.18, 1.18)
    ax_svd.axis("off")

    theta_deg = 24.0
    th = math.radians(theta_deg)
    v1 = np.array([math.cos(th), math.sin(th)])
    v2 = np.array([-math.sin(th), math.cos(th)])

    ax_svd.add_patch(Circle((0.0, 0.0), 0.92, facecolor="none", edgecolor=DIM, linestyle="--", linewidth=1.1, alpha=0.45, zorder=2))
    u_ell = subprogress(u, 0.14, 0.55)
    a_rad = lerp(0.92, 1.24, u_ell)
    b_rad = lerp(0.92, 0.21, u_ell)

    for lw_m, al_m in ((5.5, 0.10), (3.2, 0.22), (1.8, 0.95)):
        ax_svd.add_patch(Ellipse(
            (0.0, 0.0), width=2.0 * a_rad, height=2.0 * b_rad, angle=theta_deg,
            facecolor=MINT if lw_m < 2.0 else "none",
            edgecolor=MINT, linewidth=lw_m,
            alpha=0.14 if lw_m < 2.0 else al_m, zorder=3,
        ))

    draw_glow_line(ax_svd, [-1.32 * v1[0], 1.32 * v1[0]], [-1.32 * v1[1], 1.32 * v1[1]], color=MINT, lw=2.4, alpha=0.85, zorder=5)
    ax_svd.plot([-0.42 * v2[0], 0.42 * v2[0]], [-0.42 * v2[1], 0.42 * v2[1]], "--", color=DIM, lw=1.1, alpha=0.65, zorder=4)
    ax_svd.text(1.26 * v1[0], 1.26 * v1[1] + 0.07, r"$v_1$ (kept)", color=MINT, fontsize=10.2, fontweight="bold", ha="center")

    c1 = float(np.dot(vec, v1)) * (a_rad / 0.92)
    c2 = float(np.dot(vec, v2)) * (b_rad / 0.92)
    w_vec = c1 * v1 + c2 * v2
    w_kept = c1 * v1

    draw_glow_arrow(ax_svd, 0.0, 0.0, w_vec[0], w_vec[1], color=WHITE, lw=2.3, head_scale=12.0, alpha=a_tok, zorder=7)
    draw_glow_arrow(ax_svd, 0.0, 0.0, w_kept[0], w_kept[1], color=MINT, lw=3.0, head_scale=14.0, alpha=a_tok, zorder=8)
    ax_svd.plot([w_vec[0], w_kept[0]], [w_vec[1], w_kept[1]], "-", color=ROSE, lw=1.8, alpha=0.9 * a_tok, zorder=8)
    ax_svd.scatter([w_vec[0]], [w_vec[1]], s=54, color=AMBER, edgecolor=WHITE, linewidth=1.0, alpha=a_tok, zorder=9)

    _draw_pill(ax_svd, -1.36, 1.02, r"Static $v_1$ captures >95% variance", color=MINT, fc="#091D19", ec=MINT, fontsize=9.8, ha="left", alpha=max(0.75, u_ell))
    stage.text(0.737, 0.174, "Single fixed subspace for every token · negligible minor-axis loss", color=MINT, fontsize=10.0, ha="center", va="center")


# ---------------------------------------------------------------------------
# Scene 4 — The 16x Architectural Flip (Real Data)
# ---------------------------------------------------------------------------

def render_scene4(fig: plt.Figure, u: float, _gu: float) -> None:
    stage = _stage_axes(fig)
    a_intro = lerp(0.55, 1.0, subprogress(u, 0.0, 0.10))
    _draw_banner(
        stage,
        "The 16× Architectural Flip: Fixed SVD vs. Dynamic Native",
        "Ratio of 90% pruning loss (SVD / Native): below 1.0× means SVD wins; above 1.0× means native wins",
        alpha=a_intro,
    )

    draw_card(stage, 0.040, 0.140, 0.920, 0.668, fc=BG_CARD, ec=BORDER, alpha=0.96 * a_intro)

    ax = fig.add_axes([0.100, 0.220, 0.840, 0.545], zorder=4)
    _style_plot_axes(ax, grid_axis="y")

    xs = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.4, 6.4, 7.4])
    vals = np.array([0.93, 0.49, 0.68, 0.11, -0.29, 1.77, 2.01, 3.52])
    names = [
        "Qwen3\n0.6B",
        "Qwen3\n4B",
        "Qwen3\n14B",
        "Qwen3\n32B",
        "Gemma 4\n31B",
        "Qwen3\n30B-A3B",
        "OLMoE\n1B-7B",
        "Gemma 4\n26B-A4B",
    ]
    colors = [CYAN, CYAN, CYAN, MINT, MINT, AMBER, AMBER, ROSE]

    ax.set_xlim(-0.65, 8.05)
    ax.set_ylim(-0.92, 4.25)
    ax.set_xticks(xs)
    ax.set_xticklabels(names, fontsize=9.8, fontweight="bold")
    ax.set_ylabel("SVD / Native Loss Ratio (×)", color=MUTED, fontsize=10.8)

    ax.axhline(0.0, color=BORDER, lw=1.2, zorder=2)
    ax.axhline(1.0, color=WHITE, ls="--", lw=1.3, alpha=0.65, zorder=2)
    # Place Parity label cleanly above the low 0.49x & 0.68x bars so it never overlaps 0.93x
    ax.text(
        1.50, 1.12, "1.0× Parity (Native = SVD)",
        color=TEXT, fontsize=9.5, fontweight="bold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#0A101C", edgecolor="none", alpha=0.92),
        zorder=7,
    )

    ax.axvline(4.7, color=DIM, ls=":", lw=1.4, alpha=0.75, zorder=2)
    ax.text(2.0, 3.96, "DENSE MODELS  —  Fixed SVD Wins (< 1.0×)", color=MINT, fontsize=11.0, fontweight="bold", ha="center", va="center")
    ax.text(6.4, 3.96, "MoE MODELS  —  Native Neurons Win (> 1.0×)", color=AMBER, fontsize=11.0, fontweight="bold", ha="center", va="center")

    bar_starts = [0.05, 0.11, 0.17, 0.24, 0.34, 0.48, 0.56, 0.64]
    for i, (x_i, v_i, col, t0) in enumerate(zip(xs, vals, colors, bar_starts)):
        p_bar = ease_out(clamp01((u - t0) / 0.20))
        if p_bar <= 0.0:
            continue
        cur_v = v_i * p_bar
        if i in (3, 4):
            ax.bar([x_i], [cur_v], width=0.64, color=col, alpha=0.20, zorder=3)
        ax.bar(
            [x_i], [cur_v], width=0.56, color=col, alpha=0.90,
            edgecolor=WHITE if i in (3, 4) else col, linewidth=1.0 if i in (3, 4) else 0.8, zorder=4,
        )

        if p_bar > 0.72:
            a_lbl = subprogress(p_bar, 0.72, 1.0)
            if i == 0:
                # Inside top of 0.93x bar so it stays cleanly clear of 1.0x parity line
                ax.text(
                    x_i, 0.50, f"{v_i:.2f}×",
                    color=BG, fontsize=10.6, fontweight="bold", ha="center", va="center", alpha=a_lbl, zorder=8,
                )
            elif v_i >= 0:
                ax.text(
                    x_i, cur_v + 0.10, f"{v_i:.2f}×",
                    color=col, fontsize=10.6, fontweight="bold", ha="center", va="bottom", alpha=a_lbl,
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="#0A101C", edgecolor="none", alpha=0.88 * a_lbl),
                    zorder=8,
                )
            else:
                ax.text(
                    x_i, cur_v - 0.07, f"{v_i:.2f}×",
                    color=MINT, fontsize=10.6, fontweight="bold", ha="center", va="top", alpha=a_lbl, zorder=8,
                )

    a_hero_dense = subprogress(u, 0.44, 0.62)
    if a_hero_dense > 0.0:
        _draw_pill(ax, 3.0, 0.80, "9× better\nthan native!", color=MINT, fc="#091D19", ec=MINT, fontsize=9.2, alpha=a_hero_dense, zorder=10)
        _draw_pill(ax, 4.0, -0.71, "Lowers raw NLL!", color=MINT, fc="#091D19", ec=MINT, fontsize=8.8, alpha=a_hero_dense, zorder=10)

    a_flip = subprogress(u, 0.76, 0.94)
    if a_flip > 0.0:
        bx0, bx1 = 3.0, 5.4
        by_top = 2.65
        ax.plot([bx0, bx0, bx1, bx1], [1.20, by_top, by_top, 2.08], color=WHITE, lw=1.6, alpha=0.85 * a_flip, zorder=7)
        _draw_pill(
            ax, 4.2, 2.88, "16× Architectural Flip\n(0.11× vs. 1.77×)",
            color=WHITE, fc="#131F35", ec=CYAN, fontsize=10.2, alpha=a_flip, zorder=11,
        )


# ---------------------------------------------------------------------------
# Scene 5 — Write-Space Effective Rank (r_eff / d)
# ---------------------------------------------------------------------------

def render_scene5(fig: plt.Figure, u: float, _gu: float) -> None:
    stage = _stage_axes(fig)
    a_intro = lerp(0.55, 1.0, subprogress(u, 0.0, 0.10))
    _draw_banner(
        stage,
        "Write-Space Effective Rank (r_eff / d)",
        r"MLP output covariance $C = \mathbb{E}[\Delta x^\top \Delta x]$: deep dense collapses to a static subspace; MoEs spread writes broadly",
        alpha=a_intro,
    )

    draw_card(stage, 0.040, 0.140, 0.545, 0.668, fc=BG_CARD, ec=BORDER, alpha=0.96 * a_intro)
    stage.text(0.058, 0.782, "Output Covariance Eigenvalue Spectrum", color=TEXT, fontsize=13.0, fontweight="bold", va="center", alpha=a_intro)
    stage.text(0.058, 0.748, r"Profiles calibrated to measured Roy–Vetterli rank $r_{\mathrm{eff}} / d = \exp(H(p)) / d$", color=MUTED, fontsize=9.8, va="center", alpha=a_intro)

    draw_card(stage, 0.605, 0.140, 0.355, 0.668, fc=BG_CARD, ec=BORDER, alpha=0.96 * a_intro)
    stage.text(0.623, 0.782, "Measured Effective Rank", color=TEXT, fontsize=13.0, fontweight="bold", va="center", alpha=a_intro)
    stage.text(0.942, 0.782, "r_eff / d", color=CYAN, fontsize=10.8, fontweight="bold", ha="right", va="center", alpha=a_intro)

    # Left spectral decay axes
    ax_s = fig.add_axes([0.100, 0.215, 0.460, 0.500], zorder=4)
    _style_plot_axes(ax_s, grid_axis="both")
    ax_s.set_xlim(-0.02, 1.02)
    ax_s.set_ylim(-0.03, 1.08)
    ax_s.set_xlabel("Normalized Mode Index (i / d)", color=MUTED, fontsize=10.4)
    ax_s.set_ylabel(r"Normalized Eigenvalue ($\lambda_i / \lambda_1$)", color=MUTED, fontsize=10.4)

    u_dense = subprogress(u, 0.06, 0.50)
    if u_dense > 0.0:
        n_d = max(2, int(round(u_dense * len(_SPEC_X))))
        xd = _SPEC_X[:n_d]
        yd_g = _SPEC_GEMMA31B[:n_d]
        yd_q = _SPEC_QWEN32B[:n_d]
        ax_s.fill_between(xd, 0.0, yd_q, color=CYAN, alpha=0.14, zorder=3)
        draw_glow_line(ax_s, xd, yd_q, color=CYAN, lw=2.6, zorder=5)
        draw_glow_line(ax_s, xd, yd_g, color=VIOLET, lw=2.8, zorder=6)

        if u_dense > 0.60:
            a_lbl_d = subprogress(u_dense, 0.60, 1.0)
            _draw_pill(ax_s, 0.17, 0.88, "Gemma-4-31B\nr_eff / d = 0.003", color=VIOLET, fc="#140F24", ec=VIOLET, fontsize=9.2, ha="left", alpha=a_lbl_d, zorder=9)
            ax_s.plot([0.165, 0.015], [0.84, 0.58], color=VIOLET, lw=1.0, alpha=0.8 * a_lbl_d, zorder=8)
            _draw_pill(ax_s, 0.34, 0.20, "Qwen3 Dense\n0.14 – 0.24", color=CYAN, fc="#0B1828", ec=CYAN, fontsize=9.4, ha="left", alpha=a_lbl_d, zorder=9)
            ax_s.plot([0.335, 0.16], [0.22, 0.22], color=CYAN, lw=1.0, alpha=0.8 * a_lbl_d, zorder=8)

    u_moe = subprogress(u, 0.40, 0.78)
    if u_moe > 0.0:
        n_m = max(2, int(round(u_moe * len(_SPEC_X))))
        xm = _SPEC_X[:n_m]
        ym = _SPEC_MOE_OLMOE[:n_m]
        ym30 = _SPEC_MOE_30B[:n_m]
        ax_s.fill_between(xm, 0.0, ym, color=AMBER, alpha=0.14, zorder=2)
        draw_glow_line(ax_s, xm, ym30, color=AMBER, lw=2.0, alpha=0.72, zorder=4)
        draw_glow_line(ax_s, xm, ym, color=AMBER, lw=2.8, zorder=5)
        if u_moe > 0.65:
            a_lbl_m = subprogress(u_moe, 0.65, 1.0)
            _draw_pill(ax_s, 0.52, 0.64, "MoE Routing Plateau\n0.30 – 0.37 (2.2–2.7× rank)", color=AMBER, fc="#1F160A", ec=AMBER, fontsize=9.4, ha="left", alpha=a_lbl_m, zorder=10)
            ax_s.plot([0.515, 0.40], [0.58, 0.45], color=AMBER, lw=1.1, alpha=0.85 * a_lbl_m, zorder=8)

    # Right horizontal bar chart
    ax_r = fig.add_axes([0.742, 0.370, 0.198, 0.375], zorder=4)
    _style_plot_axes(ax_r, grid_axis="x")
    r_labels = [
        "Gemma-4-31B",
        "Qwen3-14B",
        "Qwen3-32B",
        "Qwen3-0.6B",
        "30B-A3B MoE",
        "OLMoE MoE",
    ]
    r_vals = [0.003, 0.136, 0.182, 0.239, 0.300, 0.372]
    r_cols = [VIOLET, CYAN, CYAN, CYAN, AMBER, AMBER]
    ry = np.arange(len(r_labels), dtype=float)

    ax_r.set_xlim(0.0, 0.50)
    ax_r.set_ylim(-0.55, 5.55)
    ax_r.set_yticks(ry)
    ax_r.set_yticklabels(r_labels, fontsize=9.4, fontweight="bold")
    ax_r.set_xticks([0.0, 0.2, 0.4])
    ax_r.axhline(3.5, color=DIM, ls=":", lw=1.1, alpha=0.75)

    for idx_r, (y_r, v_r, col_r) in enumerate(zip(ry, r_vals, r_cols)):
        t0 = 0.14 + 0.10 * idx_r
        p_b = ease_out(clamp01((u - t0) / 0.20))
        if p_b <= 0.0:
            continue
        cur = max(0.008 if idx_r == 0 else 0.0, v_r * p_b)
        ax_r.barh([y_r], [cur], height=0.58, color=col_r, alpha=0.90, zorder=4)
        if p_b > 0.70:
            ax_r.text(
                cur + 0.014, y_r, f"{v_r:.3f}", color=col_r, fontsize=9.4, fontweight="bold",
                va="center", alpha=subprogress(p_b, 0.70, 1.0),
            )

    a_badge_r = subprogress(u, 0.65, 0.90)
    if a_badge_r > 0.0:
        _draw_pill(ax_r, 0.355, 0.72, "MoEs: 2.2–2.7×\nhigher rank", color=AMBER, fc="#1F160A", ec=AMBER, fontsize=8.8, alpha=a_badge_r, zorder=9)

    a_take = subprogress(u, 0.68, 0.92)
    if a_take > 0.0:
        draw_card(stage, 0.623, 0.162, 0.319, 0.165, fc="#0C1726", ec=MINT, lw=1.3, alpha=0.96 * a_take, radius=0.012, zorder=8)
        stage.text(0.639, 0.300, "TAKEAWAY", color=MINT, fontsize=9.8, fontweight="bold", va="center", alpha=a_take, zorder=9)
        stage.text(
            0.639, 0.232,
            "• Deep dense: writes collapse into a static\n  low-rank subspace (fixed SVD wins)\n• MoE routing: preserves high-rank diversity",
            color=TEXT, fontsize=9.8, va="center", linespacing=1.32, alpha=a_take, zorder=9,
        )


# ---------------------------------------------------------------------------
# Episode Entrypoint
# ---------------------------------------------------------------------------

def build_scenes() -> list[Scene]:
    return [
        Scene(
            name="Non-Monotonic Rebound",
            narration=(
                "Dense Qwen3 pruning loss drops steadily to 13.7 percent at 14B, "
                "then rebounds to 29.1 percent at 64 layers, repeating in Gemma 4."
            ),
            caption=r"90% neuron pruning loss falls 0.6B $\rightarrow$ 14B (13.7%), then rebounds sharply at 60–64 layers in Qwen3 and Gemma 4.",
            render_fn=render_scene1,
            pad_after=0.55,
        ),
        Scene(
            name="Depth Compounding",
            narration=(
                "Why does depth break naive scaling? Small residual errors multiply across 64 layers. "
                "As d over L drops from 128 to 80, fit R squared jumps from 0.79 to 0.92."
            ),
            caption=r"Per-layer residual errors compound across 64 layers: d/L drops $128 \rightarrow 80$, boosting scaling fit $R^2$ from 0.79 to 0.92.",
            render_fn=render_scene2,
            pad_after=0.55,
        ),
        Scene(
            name="Neurons vs. Fixed SVD",
            narration=(
                "Compare two 90 percent cuts: native pruning picks fresh neurons per token, "
                "while fixed SVD locks onto W down's top singular ellipse, capturing nearly all variance."
            ),
            caption="Dynamic native neurons switch axes per token; fixed SVD captures output variance in W_down's top singular ellipse.",
            render_fn=render_scene3,
            pad_after=0.55,
        ),
        Scene(
            name="16x Architectural Flip",
            narration=(
                "Real weights show a 16-fold flip. Fixed SVD beats native neurons 9-to-1 in 32B dense "
                "and lowers Gemma 4 31B loss, while MoEs stay native-superior."
            ),
            caption="The 16× architectural flip: fixed SVD wins in deep dense (0.11×, -0.29×), while MoEs strongly favor native neurons (1.77×–3.52×).",
            render_fn=render_scene4,
            pad_after=0.55,
        ),
        Scene(
            name="Write-Space Rank",
            narration=(
                "Output covariance spectra explain why. Deep dense writes collapse to rank 0.003 on Gemma 4 31B, "
                "while MoE routing keeps over double the effective rank."
            ),
            caption="Deep dense models collapse writes into a static low-rank subspace (r_eff/d = 0.003–0.24); MoE routing holds 2.2–2.7× higher rank.",
            render_fn=render_scene5,
            pad_after=0.70,
        ),
    ]


def main() -> None:
    out_mp4 = THIS_DIR / "ep03_subspace_flip.mp4"
    contact_png = THIS_DIR / "contact_ep03.png"
    scenes = build_scenes()
    meta = render_episode(
        out_mp4=out_mp4,
        ep_tag="EP 03",
        ep_title="THE SUBSPACE FLIP · Depth & SVD vs. Neurons",
        scenes=scenes,
        contact_sheet_png=contact_png,
    )
    print(meta)


if __name__ == "__main__":
    main()
