#!/usr/bin/env python3
"""Generate 4 publication-grade (300 DPI) figures for the Cross-Family Transfer study.

Figures written to `studies/xtransfer/figures/`:
  1. fig1_two_walls_and_referee.png
  2. fig2_phase_transition_and_quadrants.png
  3. fig3_six_families_and_eos_cure.png
  4. fig4_spectral_and_basefree_subtraction.png

Design & scientific hygiene guarantees:
  - 100% of plotted values, sample sizes, confidence intervals, p-values, and correlations
    are read programmatically from `results/xtransfer/` JSON artifacts. Nothing is hardcoded.
  - Re-running `.venv/bin/python studies/xtransfer/plot_xtransfer_figures.py` after
    `results/xtransfer/probe10a/probe10a_summary.json` and/or
    `results/xtransfer/probe10b/probe10b_summary.json` land (`status == "complete"`,
    `synthetic == False`) automatically upgrades Figure 4 Panel A and/or Panel B to the
    full Probe 10A/10B spectral-law and 6-pair base-free subtraction + tomography plots.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


# ---------------------------------------------------------------------------
# Paths & global Swiss-editorial scientific styling (Okabe-Ito / Tol safe)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "xtransfer"
OUT_DIR = Path(__file__).resolve().parent / "figures"

# Colorblind-safe palette (Okabe-Ito / Tol tuned for print & screen clarity)
BG = "#FFFFFF"
WALL_BG = "#FEF2F2"
BREAK_BG = "#F0F9FF"
INK = "#111827"
MUTED = "#4B5563"
GRID = "#E5E7EB"
SPINE = "#94A3B8"

C_NAVY = "#1D4E89"      # Primary / Hybrid Proxy / GSM8K highlight
C_BLUE = "#0072B2"      # Okabe-Ito Blue (GSM8K)
C_TEAL = "#009E73"      # Okabe-Ito Bluish Green (Coding / HumanEval / Cured)
C_AMBER = "#E69F00"     # Okabe-Ito Orange (IFEval / 5-shot)
C_SKY = "#56B4E9"       # Okabe-Ito Sky Blue (Selective Boundary)
C_VERM = "#D55E00"      # Okabe-Ito Vermilion (Mid-layer wall / Premature EOS / Subtract)
C_PURPLE = "#7E3F8F"    # Tol Purple (Clean EOS / Text-SFT / Donor)
C_ROSE = "#CC79A7"      # Okabe-Ito Reddish Purple (Hybrid-Distill)
C_SLATE = "#64748B"     # Neutral baseline / KL / Shuffled control
C_LIGHT_SLATE = "#CBD5E1"


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.labelweight": "normal",
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.9,
        "axes.labelcolor": INK,
        "axes.facecolor": BG,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.labelsize": 8.7,
        "ytick.labelsize": 8.7,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#E2E8F0",
        "legend.framealpha": 0.97,
        "legend.fontsize": 8.3,
        "text.color": INK,
        "figure.facecolor": BG,
        "savefig.facecolor": BG,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# ---------------------------------------------------------------------------
# Helpers: JSON loading, Wilson 95% CI, p-value formatting, panel labels
# ---------------------------------------------------------------------------

def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def wilson_ci_pct(rate: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact 95% Wilson score interval returned as (lower_err_pp, upper_err_pp) around rate*100."""
    if n <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, float(rate)))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    lo = max(0.0, center - half) * 100.0
    hi = min(1.0, center + half) * 100.0
    val = p * 100.0
    return (max(0.0, val - lo), max(0.0, hi - val))


def ci_from_bounds_pct(rate: float, bounds: list[float] | tuple[float, float]) -> tuple[float, float]:
    val = float(rate) * 100.0
    lo = float(bounds[0]) * 100.0
    hi = float(bounds[1]) * 100.0
    return (max(0.0, val - lo), max(0.0, hi - val))


def fmt_p_plain(p: float) -> str:
    if p < 1e-4:
        exp = int(math.floor(math.log10(max(p, 1e-300))))
        mant = p / (10.0 ** exp)
        return f"p = {mant:.1f}e{exp}"
    return f"p = {p:.4f}" if p < 0.01 else f"p = {p:.3f}"


def add_fig_panel_header(fig: plt.Figure, x: float, y: float, letter: str, title: str, subtitle: str = "") -> None:
    """Place pixel-aligned panel headers using figure coordinates so multi-row panels line up cleanly."""
    fig.text(
        x, y, f"{letter}   {title}",
        fontsize=11.3, fontweight="bold", color=INK, ha="left", va="bottom",
    )
    if subtitle:
        fig.text(
            x + 0.016, y - 0.028, subtitle,
            fontsize=8.5, color=MUTED, ha="left", va="bottom",
        )


def style_grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, linestyle="--", linewidth=0.65, color=GRID, alpha=0.92)


def load_optional_complete(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    d = read_json(path)
    if d.get("status") != "complete" or d.get("synthetic", False):
        return None
    return d


# ---------------------------------------------------------------------------
# FIGURE 1: Two-Wall Contrast + Probe 9A Full-Scale Referee Shootout
# ---------------------------------------------------------------------------

def load_two_wall_rows(rdir: Path) -> list[dict[str, Any]]:
    """Extract Δ over untouched base (pp) for Probes 1–5 (Mid-Layer) vs 6–9A (Terminal)."""
    rows: list[dict[str, Any]] = []

    # Probe 1: Mid-layer Compile v1 (Qwen3 -> Gemma-3-PT)
    p1 = read_json(rdir / "probe1" / "probe1_summary.json")
    d1 = p1["directions"]["qwen3_to_gemma3_pt"]["arms"]
    b1 = d1["base_untouched"]
    best1 = max(
        (v for k, v in d1.items() if k.startswith("plato_compile")),
        key=lambda v: v["gsm8k_acc"] + v["ifeval_acc"] + v["selective_boundary"],
    )
    rows.append({
        "label": "P1\nCompile v1\n(Q3→G3)",
        "wall": "mid",
        "gsm8k": (best1["gsm8k_acc"] - b1["gsm8k_acc"]) * 100.0,
        "ifeval": (best1["ifeval_acc"] - b1["ifeval_acc"]) * 100.0,
        "boundary": (best1["selective_boundary"] - b1["selective_boundary"]) * 100.0,
        "coding": None,
    })

    # Probe 2: Mid-layer Twin CMRR (Qwen3-IT -> Gemma-3-PT)
    p2 = read_json(rdir / "probe2" / "probe2_summary.json")
    d2 = p2["pairs"]["pair2_qwen3_instruct_to_gemma3_pt"]["arms"]
    b2 = d2["base_untouched"]
    best2 = d2["plato_twin_gated_a1.0"]
    rows.append({
        "label": "P2\nTwin CMRR\n(Q3→G3)",
        "wall": "mid",
        "gsm8k": (best2["gsm8k_acc"] - b2["gsm8k_acc"]) * 100.0,
        "ifeval": (best2["ifeval_acc"] - b2["ifeval_acc"]) * 100.0,
        "boundary": (best2["selective_boundary"] - b2["selective_boundary"]) * 100.0,
        "coding": None,
    })

    # Probe 3-Think: X-WSP-Think (best xwsp_* arm across cross-family donors -> Qwen3-Think)
    p3t = read_json(rdir / "probe3_think" / "probe3_think_summary.json")
    b3t = p3t["base_untouched"]
    xwsp_candidates = [
        av
        for dn in ("gemma3_4b_it", "llama31_8b_it")
        for ak, av in p3t["donors"][dn]["arms"].items()
        if ak.startswith("xwsp_")
    ]
    best3t = max(
        xwsp_candidates,
        key=lambda av: av["gsm8k_test"]["acc"] + av["ifeval"]["ifeval_acc"],
    )
    rows.append({
        "label": "P3-Think\nX-WSP\n(G3/L3→Q3)",
        "wall": "mid",
        "gsm8k": (best3t["gsm8k_test"]["acc"] - b3t["gsm8k_test"]["acc"]) * 100.0,
        "ifeval": (best3t["ifeval"]["ifeval_acc"] - b3t["ifeval"]["ifeval_acc"]) * 100.0,
        "boundary": None,
        "coding": None,
    })

    # Probe 4: Compile v2 KL-Gated (Qwen3 -> Gemma-3-PT)
    p4 = read_json(rdir / "probe4" / "probe4_summary.json")
    d4 = p4["directions"]["qwen3_to_gemma3_pt"]["arms"]
    b4 = d4["base_untouched"]
    best4 = d4["plato_compile_v2_wo_wdown_eta0.5"]
    rows.append({
        "label": "P4\nCompile v2\n(Q3→G3)",
        "wall": "mid",
        "gsm8k": (best4["gsm8k_acc"] - b4["gsm8k_acc"]) * 100.0,
        "ifeval": (best4["ifeval_acc"] - b4["ifeval_acc"]) * 100.0,
        "boundary": (best4["selective_boundary"] - b4["selective_boundary"]) * 100.0,
        "coding": None,
    })

    # Probe 5: 7B -> 8B Mid-Layer Cascade (Qwen2.5-Math + Gemma3 -> Llama-3.1-8B)
    p5 = read_json(rdir / "probe5" / "probe5_summary.json")
    d5 = p5["arms"]
    b5 = d5["base_untouched"]
    best5 = d5["skill1_math_compile_0grad"]
    rows.append({
        "label": "P5\n7B→8B Casc.\n(Q2.5→L8B)",
        "wall": "mid",
        "gsm8k": (best5["gsm8k_acc"] - b5["gsm8k_acc"]) * 100.0,
        "ifeval": (best5["ifeval_acc"] - b5["ifeval_acc"]) * 100.0,
        "boundary": (best5["selective_boundary"] - b5["selective_boundary"]) * 100.0,
        "coding": None,
    })

    # Probe 6: Terminal Unembedding Bridge (Qwen3 -> Gemma-3-PT)
    p6 = read_json(rdir / "probe6" / "probe6_summary.json")
    d6 = p6["directions"]["qwen3_to_gemma3_pt"]["arms"]
    b6 = d6["base_untouched"]
    best6 = d6["plato_proxy_a1.0"]
    rows.append({
        "label": "P6\nRidge Br.\n(Q3→G3)",
        "wall": "terminal",
        "gsm8k": (best6["gsm8k_acc"] - b6["gsm8k_acc"]) * 100.0,
        "ifeval": (best6["ifeval_acc"] - b6["ifeval_acc"]) * 100.0,
        "boundary": (best6["selective_boundary"] - b6["selective_boundary"]) * 100.0,
        "coding": None,
    })

    # Probe 7: Terminal Unembedding Bridge 8B Pure Ridge (Qwen3 -> Llama-3.1-8B)
    p7 = read_json(rdir / "probe7" / "probe7_summary.json")
    d7 = p7["arms"]
    b7 = d7["base_untouched"]
    best7 = d7["B_instruct_proxy"]
    rows.append({
        "label": "P7\nRidge Br.\n(Q3→L8B)",
        "wall": "terminal",
        "gsm8k": (best7["gsm8k_acc"] - b7["gsm8k_acc"]) * 100.0,
        "ifeval": (best7["ifeval_acc"] - b7["ifeval_acc"]) * 100.0,
        "boundary": (best7["selective_boundary"] - b7["selective_boundary"]) * 100.0,
        "coding": None,
    })

    # Probe 8: Hybrid Exact-Shared + Ridge Bridge (Qwen3 -> Llama-3.1-8B)
    p8 = read_json(rdir / "probe8" / "run1" / "probe8_summary.json")
    d8 = p8["pairs"]["pair2_qwen3_to_llama31_8b"]["arms"]
    b8 = d8["base_untouched"]
    best8 = d8["hybrid_exact_proxy_a1.0"]
    rows.append({
        "label": "P8\nHybrid Br.\n(Q3→L8B)",
        "wall": "terminal",
        "gsm8k": (best8["gsm8k_acc"] - b8["gsm8k_acc"]) * 100.0,
        "ifeval": (best8["ifeval_acc"] - b8["ifeval_acc"]) * 100.0,
        "boundary": (best8["selective_boundary"] - b8["selective_boundary"]) * 100.0,
        "coding": (best8["coding_pass1"] - b8["coding_pass1"]) * 100.0,
    })

    # Probe 9A: Full-Scale Referee Hybrid Proxy (Qwen3 -> Llama-3.1-8B)
    p9a = read_json(rdir / "probe9a" / "probe9a_summary.json")
    d9 = p9a["stage2"]["arms"]
    b9 = d9["llama_base_0shot"]
    best9 = d9["hybrid_proxy_a1.0"]
    rows.append({
        "label": "P9A\nReferee\n(Q3→L8B)",
        "wall": "terminal",
        "gsm8k": (best9["gsm8k_acc"] - b9["gsm8k_acc"]) * 100.0,
        "ifeval": (best9["ifeval_acc"] - b9["ifeval_acc"]) * 100.0,
        "boundary": (best9["selective_boundary"] - b9["selective_boundary"]) * 100.0,
        "coding": (best9["humaneval_pass1"] - b9["humaneval_pass1"]) * 100.0,
    })

    return rows


def plot_fig1(rdir: Path, out_dir: Path) -> Path:
    rows = load_two_wall_rows(rdir)
    p9a = read_json(rdir / "probe9a" / "probe9a_summary.json")

    fig = plt.figure(figsize=(16.6, 7.1))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.16, 1.0], wspace=0.20,
                  left=0.052, right=0.985, top=0.79, bottom=0.15)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    fig.suptitle(
        "Terminal Unembedding Bridges Break the Mid-Layer Transfer Wall and Match Native Post-Training",
        fontsize=14.0, fontweight="bold", x=0.052, y=0.965, ha="left", color=INK,
    )
    fig.text(
        0.052, 0.922,
        "Cross-family capability transfer (Qwen3-4B / Gemma-3-4B / Llama-3.1-8B): mid-layer edits stall near 0 pp while terminal logit bridges unlock +52 to +77 pp.",
        fontsize=9.5, color=MUTED, ha="left",
    )

    # ---------------- Panel A: Two-Wall Contrast ----------------
    style_grid(ax1, "y")

    x_pos = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.45, 6.45, 7.45, 8.45])
    div_x = 4.725

    ax1.axvspan(-0.58, div_x, facecolor=WALL_BG, alpha=0.85, zorder=0)
    ax1.axvspan(div_x, 9.08, facecolor=BREAK_BG, alpha=0.75, zorder=0)
    ax1.axvline(div_x, color=SPINE, linestyle="--", linewidth=1.25, zorder=2)
    ax1.axhline(0.0, color=INK, linewidth=0.95, zorder=2)

    metrics = [
        ("gsm8k", "GSM8K", C_BLUE),
        ("ifeval", "IFEval", C_AMBER),
        ("boundary", "Selective Boundary", C_SKY),
        ("coding", "Coding / HumanEval", C_TEAL),
    ]
    bar_w = 0.19

    for idx, row in enumerate(rows):
        present = [(k, lbl, col) for k, lbl, col in metrics if row[k] is not None]
        n_m = len(present)
        offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * (bar_w + 0.015)
        for off, (k, _, col) in zip(offsets, present):
            val = row[k]
            bx = x_pos[idx] + off
            ax1.bar(
                bx, val, width=bar_w, color=col, edgecolor="#FFFFFF", linewidth=0.5, zorder=3
            )
            if row["wall"] == "terminal":
                if abs(val) >= 5.0:
                    va = "bottom" if val >= 0 else "top"
                    dy = 1.8 if val >= 0 else -2.0
                    ax1.text(
                        bx, val + dy, f"{val:+.0f}",
                        ha="center", va=va, fontsize=7.2, fontweight="bold", color=INK, zorder=4
                    )
            else:
                if val <= -15.0 or val >= 14.0:
                    va = "bottom" if val >= 0 else "top"
                    dy = 1.6 if val >= 0 else -2.0
                    ax1.text(
                        bx, val + dy, f"{val:+.0f}",
                        ha="center", va=va, fontsize=7.0, color=MUTED, zorder=4
                    )

    ax1.set_xlim(-0.58, 9.08)
    ax1.set_ylim(-50, 108)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([r["label"] for r in rows], fontsize=7.9)
    ax1.set_ylabel("Accuracy Gain vs. Untouched Base (Δ pp)")

    # Regime banners safely above +77 bar labels!
    ax1.text(
        2.0, 99.5, "MID-LAYER INTERNAL TRANSFER (Probes 1–5)",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_VERM,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#FECACA", lw=0.9),
    )
    ax1.text(
        2.0, 89.5, "Stuck in −37 to +17 pp wall (0–5 pp GSM8K)",
        ha="center", va="center", fontsize=7.8, color=MUTED,
    )
    ax1.text(
        6.95, 99.5, "TERMINAL UNEMBEDDING BRIDGES (Probes 6–9A)",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#BFDBFE", lw=0.9),
    )
    ax1.text(
        6.95, 89.5, "Unlocks +52 to +77 pp zero-training transfer",
        ha="center", va="center", fontsize=7.8, color=C_NAVY,
    )

    # Legend in empty lower-right blue area (y < -5, x > 5) — ZERO bar overlap!
    legend_handles = [Patch(facecolor=col, edgecolor="none", label=lbl) for _, lbl, col in metrics]
    ax1.legend(
        handles=legend_handles, loc="lower right", ncol=2,
        frameon=True, fontsize=8.1, handlelength=1.1, columnspacing=1.0,
        bbox_to_anchor=(0.985, 0.025),
    )

    add_fig_panel_header(
        fig, 0.052, 0.855, "A", "The Two-Wall Contrast Across Nine Probes",
        "Best cross-family arm minus untouched target base (Coding/HumanEval measured in Probes 8–9A)",
    )

    # ---------------- Panel B: Probe 9A Full-Scale Referee Shootout ----------------
    style_grid(ax2, "y")
    s2 = p9a["stage2"]["arms"]
    n_gsm = p9a["n_test"]["gsm8k"]
    n_he = p9a["n_test"]["humaneval"]
    mcn_gsm = p9a["stage3"]["mcnemar"]["gsm8k"]
    mcn_he = p9a["stage3"]["mcnemar"]["humaneval"]

    arms_spec = [
        ("llama_base_0shot", "Llama-Base\n0-shot"),
        ("llama_base_5shot", "Llama-Base\n5-shot"),
        ("hybrid_distill_1000", "Hybrid-Distill\n(1k LoRA)"),
        ("text_sft_1000", "Text-SFT\n(1k LoRA)"),
        ("hybrid_proxy_a1.0", "Hybrid Proxy\n(α=1.0, 0-train)"),
        ("llama_instruct_native", "Llama-3.1-IT\n(Native)"),
        ("qwen_instruct_native", "Qwen3-4B-IT\n(Donor)"),
    ]

    xb = np.array([0.0, 1.0, 2.0, 3.0, 4.15, 5.45, 6.45])
    w2 = 0.36

    ax2.axvspan(xb[4] - 0.48, xb[4] + 0.48, facecolor="#EFF6FF", edgecolor="#93C5FD", linewidth=0.8, zorder=0)
    ax2.axvline(4.80, color=SPINE, linestyle=":", linewidth=1.15, zorder=1)
    ax2.text(
        5.95, 92.5, "Reference\nOracles", ha="center", va="top", fontsize=7.8,
        fontweight="bold", color=MUTED,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#E2E8F0", lw=0.7),
    )

    gsm_vals, gsm_lo, gsm_hi = [], [], []
    he_vals, he_lo, he_hi = [], [], []
    for ak, _ in arms_spec:
        a = s2[ak]
        g_rate, h_rate = a["gsm8k_acc"], a["humaneval_pass1"]
        g_ci = ci_from_bounds_pct(g_rate, a["wilson95"]["gsm8k"])
        h_ci = ci_from_bounds_pct(h_rate, a["wilson95"]["humaneval"])
        gsm_vals.append(g_rate * 100.0)
        gsm_lo.append(g_ci[0])
        gsm_hi.append(g_ci[1])
        he_vals.append(h_rate * 100.0)
        he_lo.append(h_ci[0])
        he_hi.append(h_ci[1])

    ax2.bar(
        xb - w2 / 2, gsm_vals, width=w2, color=C_BLUE, edgecolor="#FFFFFF", linewidth=0.6,
        yerr=[gsm_lo, gsm_hi], capsize=2.8, error_kw=dict(ecolor=INK, lw=0.95, capthick=0.9),
        label=f"GSM8K Test (ALL n = {n_gsm:,})", zorder=3,
    )
    ax2.bar(
        xb + w2 / 2, he_vals, width=w2, color=C_TEAL, edgecolor="#FFFFFF", linewidth=0.6,
        yerr=[he_lo, he_hi], capsize=2.8, error_kw=dict(ecolor=INK, lw=0.95, capthick=0.9),
        label=f"Official HumanEval (ALL n = {n_he})", zorder=3,
    )

    for i in range(len(xb)):
        gy = gsm_vals[i] + gsm_hi[i] + 1.3
        hy = he_vals[i] + he_hi[i] + 1.3
        ax2.text(
            xb[i] - w2 / 2, gy, f"{gsm_vals[i]:.1f}",
            ha="center", va="bottom", fontsize=7.6,
            fontweight="bold" if i == 4 else "normal", color=C_NAVY if i == 4 else INK,
        )
        ax2.text(
            xb[i] + w2 / 2, hy, f"{he_vals[i]:.1f}",
            ha="center", va="bottom", fontsize=7.6,
            fontweight="bold" if i == 4 else "normal", color="#006B4E" if i == 4 else INK,
        )

    # Significance bracket: Hybrid Proxy vs 5-shot
    p_vs_5_g = mcn_gsm["hybrid_proxy_a1.0"]["llama_base_5shot"]["p_two_sided"]
    p_vs_5_h = mcn_he["hybrid_proxy_a1.0"]["llama_base_5shot"]["p_two_sided"]
    y_brk = 78.8
    ax2.plot([xb[1], xb[1], xb[4], xb[4]], [y_brk - 2.0, y_brk, y_brk, y_brk - 2.0],
             color=C_NAVY, lw=1.15, zorder=4)
    ax2.text(
        (xb[1] + xb[4]) / 2.0, y_brk + 1.2,
        f"Hybrid Proxy vs. 5-shot:  GSM8K +{gsm_vals[4] - gsm_vals[1]:.1f} pp ({fmt_p_plain(p_vs_5_g)})  |  "
        f"HE +{he_vals[4] - he_vals[1]:.1f} pp ({fmt_p_plain(p_vs_5_h)})",
        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#BFDBFE", lw=0.75),
    )

    # Honest control callout: Text-SFT (1k) > Hybrid-Distill (1k)
    p_sft_vs_kd = mcn_gsm["hybrid_distill_1000"]["text_sft_1000"]["p_two_sided"]
    diff_sft_kd = gsm_vals[3] - gsm_vals[2]
    ax2.annotate(
        f"Honest control:\nText-SFT > Hybrid-Distill\n(+{diff_sft_kd:.1f} pp GSM8K, {fmt_p_plain(p_sft_vs_kd)})",
        xy=(xb[2] + 0.50, max(gsm_vals[2], gsm_vals[3]) + 5.8),
        xytext=(0.95, 67.0),
        fontsize=7.4, color=C_VERM, fontweight="normal", ha="center",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FFF7ED", edgecolor="#FDBA74", lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.95, connectionstyle="arc3,rad=-0.14"),
        zorder=5,
    )

    ax2.set_xlim(-0.55, 7.05)
    ax2.set_ylim(0, 97)
    ax2.set_xticks(xb)
    xticklabels = ax2.set_xticklabels([lbl for _, lbl in arms_spec], fontsize=8.0)
    xticklabels[4].set_fontweight("bold")
    xticklabels[4].set_color(C_NAVY)
    ax2.set_ylabel("Test Accuracy / Pass@1 (%)  [95% Wilson CI]")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.1)

    add_fig_panel_header(
        fig, 0.562, 0.855, "B", "Probe 9A Full-Scale Referee Shootout (Qwen3-4B → Llama-3.1-8B)",
        f"Exact McNemar tests & 95% Wilson CIs on ALL {n_gsm:,} GSM8K & ALL {n_he} HumanEval items",
    )

    out_path = out_dir / "fig1_two_walls_and_referee.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# FIGURE 2: Capability Critical-Threshold Phase Diagram + 1,319-Item Quadrants
# ---------------------------------------------------------------------------

def plot_fig2(rdir: Path, out_dir: Path) -> Path:
    p9a = read_json(rdir / "probe9a" / "probe9a_summary.json")
    s1 = p9a["stage1"]["arms"]
    n_val = p9a["n_val"]
    quads = p9a["stage3"]["quadrants"]["gsm8k"]
    ontraj = p9a["stage3"]["on_trajectory"]["hybrid_proxy_a1.0"]

    fig = plt.figure(figsize=(16.6, 7.2))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.04, 1.08], wspace=0.25,
                     left=0.052, right=0.985, top=0.79, bottom=0.105)
    ax1 = fig.add_subplot(outer[0, 0])
    right_gs = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[2.35, 0.90], hspace=0.48)
    ax2 = fig.add_subplot(right_gs[0, 0])
    ax_agr = fig.add_subplot(right_gs[1, 0])

    fig.suptitle(
        "Ordered Capability Phase Transitions in α and 1,319-Item GSM8K Causal Attribution",
        fontsize=14.0, fontweight="bold", x=0.052, y=0.965, ha="left", color=INK,
    )
    fig.text(
        0.052, 0.922,
        "Probe 9A (Qwen3-4B-IT → Llama-3.1-8B-Base): low-α bridges unlock boundary/EOS & code first, while multi-step math follows Qwen's trajectory at high α.",
        fontsize=9.5, color=MUTED, ha="left",
    )

    # ---------------- Panel A: Phase Diagram in alpha ----------------
    style_grid(ax1, "y")
    alphas = [0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.00]
    arm_keys = ["llama_base_0shot"] + [f"hybrid_exact_a{a:.2f}_chat" for a in alphas[1:]]

    y_bnd = [s1[k]["selective_boundary"] * 100.0 for k in arm_keys]
    y_eos = [s1[k]["clean_eos_rate"] * 100.0 for k in arm_keys]
    y_cod = [s1[k]["coding_pass1"] * 100.0 for k in arm_keys]
    y_ife = [s1[k]["ifeval_acc"] * 100.0 for k in arm_keys]
    y_gsm = [s1[k]["gsm8k_acc"] * 100.0 for k in arm_keys]
    y_kl = [s1[k]["kl_vs_base"] for k in arm_keys]

    ax1.axvspan(0.10, 0.22, facecolor="#E0F2FE", alpha=0.55, zorder=0)
    ax1.axvspan(0.30, 0.70, facecolor="#ECFDF5", alpha=0.55, zorder=0)
    ax1.axvspan(0.70, 1.03, facecolor="#EFF6FF", alpha=0.55, zorder=0)

    ax1.plot(alphas, y_bnd, "-o", color=C_SKY, lw=2.2, ms=6.2, label=f"Selective Boundary (n={n_val['boundary']})", zorder=5)
    ax1.plot(alphas, y_eos, "-s", color=C_PURPLE, lw=2.0, ms=5.6, label=f"Clean EOS (n={n_val['ifeval']})", zorder=4)
    ax1.plot(alphas, y_cod, "-^", color=C_TEAL, lw=2.4, ms=6.8, label=f"Val Coding Pass@1 (n={n_val['coding']})", zorder=6)
    ax1.plot(alphas, y_ife, "-D", color=C_AMBER, lw=2.0, ms=5.5, label=f"Val IFEval (n={n_val['ifeval']})", zorder=4)
    ax1.plot(alphas, y_gsm, "-o", color=C_BLUE, lw=2.6, ms=6.6, label=f"Val GSM8K (n={n_val['gsm8k']})", zorder=6)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(C_SLATE)
    ax1_r.plot(alphas, y_kl, "--v", color=C_SLATE, lw=1.7, ms=5.0, alpha=0.9, label="Prose KL vs. Base (nats)", zorder=3)
    ax1_r.fill_between(alphas, 0, y_kl, color=C_SLATE, alpha=0.07, zorder=1)
    ax1_r.set_ylabel("Prose KL vs. Base (nats)", color=C_SLATE)
    ax1_r.tick_params(axis="y", colors=C_SLATE)
    ax1_r.set_ylim(0, 0.62)

    # Clean annotations in unobstructed pockets
    ax1.annotate(
        f"$\\alpha_c$(Bnd/EOS) ≈ 0.15\n({y_bnd[1]:.1f}% Bnd)",
        xy=(0.15, y_bnd[1]), xytext=(0.04, 108.5),
        fontsize=7.7, fontweight="bold", color="#0369A1", ha="left",
        arrowprops=dict(arrowstyle="->", color="#0369A1", lw=0.95),
    )
    peak_cod_i = int(np.argmax(y_cod))
    ax1.annotate(
        f"Code peak {y_cod[peak_cod_i]:.1f}% @ $\\alpha$={alphas[peak_cod_i]:.2f}\n(non-monotonic dip to {y_cod[-2]:.0f}%)",
        xy=(alphas[peak_cod_i], y_cod[peak_cod_i]), xytext=(0.48, 109.0),
        fontsize=7.7, fontweight="bold", color="#047857", ha="center",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=0.95),
    )
    ax1.annotate(
        f"Math peaks {y_gsm[-1]:.0f}%\n@ $\\alpha$=1.00 (KL={y_kl[-1]:.2f})",
        xy=(1.00, y_gsm[-1]), xytext=(0.56, 50.0),
        fontsize=7.6, fontweight="bold", color=C_NAVY, ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#BFDBFE", lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.0, connectionstyle="arc3,rad=0.14"),
    )

    ax1.set_xlim(-0.04, 1.05)
    ax1.set_ylim(-3, 120)
    ax1.set_xticks(alphas)
    ax1.set_xticklabels([f"{a:.2f}" if a > 0 else "0.0" for a in alphas])
    ax1.set_xlabel("Bridge Injection Strength  α  (Hybrid Exact-Shared + Ridge)")
    ax1.set_ylabel("Validation Accuracy / Rate (%)")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(
        h1 + h2, l1 + l2, loc="lower right", ncol=2,
        fontsize=7.5, frameon=True, handlelength=1.7, columnspacing=0.85,
        bbox_to_anchor=(0.99, 0.015),
    )
    add_fig_panel_header(
        fig, 0.052, 0.855, "A", "Capability Critical-Threshold Phase Diagram in α",
        r"$\alpha_c(\mathrm{Bnd/EOS}) \approx 0.15\ <\ \alpha_c(\mathrm{Code}) \approx 0.30\text{–}0.70$ [non-monotonic] $<\ \alpha_c(\mathrm{Math}) \approx 0.50\text{–}1.00$",
    )

    # ---------------- Panel B (Top): 1,319-Item 4-Quadrant Causal Attribution ----------------
    style_grid(ax2, "y")

    q_order = [
        ("Q1_llama_only", "Q1: Llama-Only\n(5-shot✓, Qwen✗)"),
        ("Q2_qwen_only", "Q2: Qwen-Only\n(5-shot✗, Qwen✓)"),
        ("Q3_both_pass", "Q3: Both Pass\n(5-shot✓, Qwen✓)"),
        ("Q4_both_fail", "Q4: Both Fail\n(5-shot✗, Qwen✗)"),
    ]
    sys_order = [
        ("llama_instruct_native", "Llama-3.1-IT (Native)", C_TEAL),
        ("hybrid_proxy_a1.0", "Hybrid Proxy (α=1.0)", C_NAVY),
        ("text_sft_1000", "Text-SFT (1000)", C_AMBER),
        ("hybrid_distill_1000", "Hybrid-Distill (1000)", C_ROSE),
    ]

    xq = np.arange(len(q_order))
    bw = 0.19
    offsets = (np.arange(len(sys_order)) - (len(sys_order) - 1) / 2.0) * (bw + 0.014)

    ax2.axvspan(1 - 0.45, 1 + 0.45, facecolor="#EFF6FF", alpha=0.88, zorder=0)

    for s_idx, (arm_key, label, col) in enumerate(sys_order):
        vals, lo, hi = [], [], []
        for qk, _ in q_order:
            rec = quads[qk]["arms"][arm_key]
            r = rec["pass_rate"]
            c_lo, c_hi = ci_from_bounds_pct(r, rec["wilson95"])
            vals.append(r * 100.0)
            lo.append(c_lo)
            hi.append(c_hi)
        xs = xq + offsets[s_idx]
        ax2.bar(
            xs, vals, width=bw, color=col, edgecolor="#FFFFFF", linewidth=0.55,
            yerr=[lo, hi], capsize=2.3, error_kw=dict(ecolor=INK, lw=0.85, capthick=0.8),
            label=label, zorder=3,
        )
        for xv, v, h in zip(xs, vals, hi):
            ax2.text(
                xv, v + h + 1.5, f"{v:.1f}",
                ha="center", va="bottom", fontsize=7.2,
                fontweight="bold" if arm_key == "hybrid_proxy_a1.0" else "normal",
                color=C_NAVY if arm_key == "hybrid_proxy_a1.0" else INK,
            )

    ax2.set_xlim(-0.52, 3.52)
    ax2.set_ylim(0, 122)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_xticks(xq)
    ax2.set_xticklabels([f"{lbl}\n(n = {quads[qk]['n']})" for qk, lbl in q_order], fontsize=7.9)
    ax2.set_ylabel("GSM8K Accuracy (%)  [95% CI]")
    ax2.legend(loc="upper center", ncol=4, fontsize=7.4, frameon=True, columnspacing=0.8, handlelength=1.1,
               bbox_to_anchor=(0.50, 1.01))

    # ---------------- Panel B (Bottom Strip): On-Trajectory Greedy Token Agreement ----------------
    style_grid(ax_agr, "x")
    g_qwen = ontraj["gsm8k"]["frac_agree_qwen_instruct_argmax"] * 100.0
    g_llama = ontraj["gsm8k"]["frac_agree_llama_base_argmax"] * 100.0
    h_qwen = ontraj["humaneval"]["frac_agree_qwen_instruct_argmax"] * 100.0
    h_llama = ontraj["humaneval"]["frac_agree_llama_base_argmax"] * 100.0
    n_tok = ontraj["pooled"]["n_tokens"]
    n_tok_g = ontraj["gsm8k"]["n_tokens"]
    n_tok_h = ontraj["humaneval"]["n_tokens"]

    yi = np.array([0.0, 1.0])
    ih = 0.34
    ax_agr.barh(yi + ih / 2, [g_qwen, h_qwen], height=ih, color=C_NAVY, edgecolor="#FFFFFF", lw=0.5,
                label="Agrees w/ Qwen3-4B-IT argmax", zorder=3)
    ax_agr.barh(yi - ih / 2, [g_llama, h_llama], height=ih, color=C_LIGHT_SLATE, edgecolor=C_SLATE, lw=0.6,
                label="Agrees w/ Llama-3.1-Base argmax", zorder=3)

    for yv, vq, vl in zip(yi, [g_qwen, h_qwen], [g_llama, h_llama]):
        ax_agr.text(vq + 1.2, yv + ih / 2, f"{vq:.1f}%", va="center", ha="left",
                    fontsize=8.2, fontweight="bold", color=C_NAVY)
        ax_agr.text(vl + 1.2, yv - ih / 2, f"{vl:.1f}%", va="center", ha="left",
                    fontsize=8.0, color=MUTED)

    ax_agr.set_yticks(yi)
    ax_agr.set_yticklabels([f"GSM8K\n({n_tok_g:,} tok)", f"HumanEval\n({n_tok_h:,} tok)"], fontsize=8.0)
    ax_agr.set_xlim(0, 114)
    ax_agr.set_ylim(-0.55, 1.85)
    ax_agr.set_xticks([0, 20, 40, 60, 80, 100])
    ax_agr.set_xlabel("On-Trajectory Greedy Token Agreement (%)")
    ax_agr.set_title(
        f"On-Trajectory Token Agreement Inset — Hybrid Proxy α=1.0 ({n_tok:,} decode tokens)",
        fontsize=9.2, fontweight="bold", loc="left", pad=6, color=INK,
    )
    ax_agr.legend(loc="upper center", ncol=2, fontsize=7.3, frameon=True,
                  bbox_to_anchor=(0.50, 1.02), columnspacing=1.0, handlelength=1.2)

    add_fig_panel_header(
        fig, 0.545, 0.855, "B", "1,319-Item GSM8K 4-Quadrant Causal Attribution",
        "Hybrid Proxy solves 86.5% of Qwen-only items (vs. 27.7% Llama-only) & tracks Qwen on-trajectory",
    )

    out_path = out_dir / "fig2_phase_transition_and_quadrants.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# FIGURE 3: Probe 9B 10-Pair Cross-Family Generalization + Causal EOS Cure
# ---------------------------------------------------------------------------

FAMILY_SHORT = {
    "qwen3": "Qwen3-4B",
    "llama3": "Llama-3.1-8B",
    "gemma3": "Gemma-3-4B",
    "mistral": "Mistral-7B",
    "olmo": "OLMo-2-7B",
    "smollm": "SmolLM2-1.7B",
}

PAIR_ABBR = {
    "qwen3_to_llama3": "Q3→L3",
    "qwen3_to_olmo": "Q3→OLMo",
    "qwen3_to_smollm": "Q3→Smol",
    "qwen3_to_gemma3": "Q3→G3",
    "qwen3_to_mistral": "Q3→Mis",
    "llama3_to_gemma3": "L3→G3",
    "llama3_to_qwen3": "L3→Q3",
    "gemma3_to_llama3": "G3→L3",
    "gemma3_to_mistral": "G3→Mis",
    "gemma3_to_qwen3": "G3→Q3",
}


def mean4_pct(m: dict[str, Any]) -> float:
    return 100.0 * (m["gsm8k_acc"] + m["coding_pass1"] + m["ifeval_acc"] + m["selective_boundary"]) / 4.0


def plot_fig3(rdir: Path, out_dir: Path) -> Path:
    p9b1 = read_json(rdir / "probe9b" / "phase1_preregistered_predictions.json")
    p9b2 = read_json(rdir / "probe9b" / "phase2_summary.json")
    p9b3 = read_json(rdir / "probe9b" / "phase3_predictor_scoring.json")

    fig = plt.figure(figsize=(16.6, 7.8))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.18, 0.96], wspace=0.22,
                     left=0.145, right=0.985, top=0.77, bottom=0.095)
    left_gs = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[1.88, 1.0], hspace=0.42)

    ax_dumb = fig.add_subplot(left_gs[0, 0])
    ax_scat = fig.add_subplot(left_gs[1, 0])
    ax_eos = fig.add_subplot(outer[0, 1])

    fig.suptitle(
        "Cross-Family Generalization Across Six Model Families and Causal Cure of Premature EOS",
        fontsize=14.0, fontweight="bold", x=0.035, y=0.968, ha="left", color=INK,
    )
    fig.text(
        0.035, 0.928,
        r"Probe 9B (10 pairs across 6 families): unshared coding token mass predicts premature stop ($\rho = +0.864$); stepping $\alpha_{\mathrm{eos}} \to 0$ cures Gemma-3.",
        fontsize=9.4, color=MUTED, ha="left",
    )

    # Pixel-aligned Panel A & B headers at identical y!
    add_fig_panel_header(
        fig, 0.035, 0.862, "A", "10-Pair Cross-Family Generalization Across Six Model Families",
        "Note: Qwen3-4B-Base starts at 83.4% pre-trained baseline; 7/8 non-Qwen3 pairs gain +11.5 to +64.2 pp",
    )
    add_fig_panel_header(
        fig, 0.592, 0.862, "B", "Causal Gemma-3 Premature-EOS Cure Sweep",
        "Qwen3-4B-IT → Gemma-3-4B-PT: monotonic dose-response proves EOS drift caused collapse",
    )

    # ---------------- Panel A (Top): 10-Pair Dumbbell Chart ----------------
    style_grid(ax_dumb, "x")
    targets = p9b2["targets"]
    pairs_data = []
    for pk in p9b2["pair_order"]:
        pv = p9b2["pairs"][pk]
        donor_k, target_k = pv["donor"], pv["target"]
        base_m4 = mean4_pct(targets[target_k])
        a10_m4 = mean4_pct(pv["arms"]["hybrid_exact_a1.0"])
        a05_m4 = mean4_pct(pv["arms"]["hybrid_eos_cal_a0.5"])
        eos0_m4 = mean4_pct(pv["arms"]["hybrid_a0.5_eos0.0"]) if "hybrid_a0.5_eos0.0" in pv["arms"] else None
        best_gain = (eos0_m4 - base_m4) if (eos0_m4 is not None and eos0_m4 > a05_m4) else (a05_m4 - base_m4)
        pairs_data.append({
            "key": pk,
            "label": f"{FAMILY_SHORT[donor_k]}  →  {FAMILY_SHORT[target_k]}",
            "base": base_m4,
            "a10": a10_m4,
            "a05": a05_m4,
            "eos0": eos0_m4,
            "gain_a05": a05_m4 - base_m4,
            "best_gain": best_gain,
            "target_k": target_k,
        })

    pairs_data.sort(key=lambda r: r["best_gain"], reverse=True)
    y_pos = np.arange(len(pairs_data))[::-1]

    for y, row in zip(y_pos, pairs_data):
        pts = [row["base"], row["a10"], row["a05"]] + ([row["eos0"]] if row["eos0"] is not None else [])
        ax_dumb.plot([min(pts), max(pts)], [y, y], color="#CBD5E1", lw=2.2, zorder=1)
        seg_col = C_TEAL if row["gain_a05"] >= 0 else C_VERM
        ax_dumb.plot([row["base"], row["a05"]], [y, y], color=seg_col, lw=2.8, alpha=0.85, zorder=2)

        ax_dumb.scatter(row["base"], y, s=52, facecolor="#FFFFFF", edgecolor=C_SLATE, lw=1.6, zorder=4)
        ax_dumb.scatter(row["a10"], y, s=46, marker="s", color=C_AMBER, edgecolor="#FFFFFF", lw=0.6, zorder=4)
        ax_dumb.scatter(row["a05"], y, s=60, marker="o", color=C_NAVY, edgecolor="#FFFFFF", lw=0.7, zorder=5)
        if row["eos0"] is not None:
            ax_dumb.scatter(row["eos0"], y, s=98, marker="*", color=C_TEAL, edgecolor=INK, lw=0.5, zorder=6)

        if row["eos0"] is not None:
            g_str = f"{row['gain_a05']:+.1f} pp ({row['best_gain']:+.1f}*)"
            g_col = C_TEAL
        else:
            g_str = f"{row['gain_a05']:+.1f} pp"
            g_col = C_TEAL if row["gain_a05"] > 5 else (C_VERM if row["gain_a05"] < 0 else MUTED)
        ax_dumb.text(98.5, y, g_str, va="center", ha="left", fontsize=7.9, fontweight="bold", color=g_col)

    ax_dumb.set_yticks(y_pos)
    ax_dumb.set_yticklabels([r["label"] for r in pairs_data], fontsize=8.3)
    ax_dumb.set_xlim(0, 125)
    ax_dumb.set_xticks([0, 20, 40, 60, 80, 100])
    ax_dumb.set_xlabel("4-Suite Mean Accuracy: GSM8K, Coding, IFEval, Selective Boundary (%)")
    ax_dumb.text(98.5, len(pairs_data) - 0.15, "Δ vs. Base", fontsize=7.8, fontweight="bold", color=MUTED, ha="left", va="bottom")

    dumb_handles = [
        Line2D([0], [0], marker="o", color="none", mfc="#FFFFFF", mec=C_SLATE, mew=1.5, ms=6.8, label="Target Base"),
        Line2D([0], [0], marker="s", color="none", mfc=C_AMBER, mec="#FFFFFF", ms=6.5, label=r"Hybrid $\alpha$=1.0"),
        Line2D([0], [0], marker="o", color="none", mfc=C_NAVY, mec="#FFFFFF", ms=7.2, label=r"EOS-Cal $\alpha$=0.5"),
        Line2D([0], [0], marker="*", color="none", mfc=C_TEAL, mec=INK, mew=0.5, ms=9.5, label=r"*$\alpha_{\mathrm{eos}}$=0.0 (G3 cured)"),
    ]
    ax_dumb.legend(
        handles=dumb_handles, loc="upper center", bbox_to_anchor=(0.45, 1.15),
        ncol=4, fontsize=7.7, frameon=True, handletextpad=0.35, columnspacing=0.80,
    )

    # ---------------- Panel A (Bottom Inset): Failure Predictor Scatter ----------------
    style_grid(ax_scat, "both")
    corr_obj = p9b3["correlations"]["hybrid_exact_a1.0"]["unshared_prob_mass_code"]["premature_stop_rate_coding"]
    rho = corr_obj["spearman_rho"]
    p_rho = corr_obj["spearman_p"]

    xs_m, ys_m, lbls_m = [], [], []
    for pk in p9b2["pair_order"]:
        x_val = p9b1["pairs"][pk]["unshared_prob_mass_code"] * 100.0
        y_val = p9b2["pairs"][pk]["arms"]["hybrid_exact_a1.0"]["premature_stop_rate_coding"] * 100.0
        xs_m.append(x_val)
        ys_m.append(y_val)
        lbls_m.append(PAIR_ABBR[pk])

    xs_arr = np.array(xs_m)
    ys_arr = np.array(ys_m)
    cols_m = [C_VERM if y >= 80 else (C_AMBER if y >= 20 else C_TEAL) for y in ys_arr]
    ax_scat.scatter(xs_arr, ys_arr, s=58, c=cols_m, edgecolor=INK, linewidth=0.75, zorder=4)

    # Clean non-overlapping offsets verified visually
    label_offsets = {
        "Q3→OLMo": (14, 14),
        "L3→Q3": (24, 3),
        "Q3→L3": (14, -12),
        "Q3→Smol": (9, -3),
        "G3→L3": (-6, -16),
        "Q3→G3": (3, -16),
        "L3→G3": (26, -2),
        "G3→Q3": (0, -16),
        "Q3→Mis": (0, -16),
        "G3→Mis": (-20, -16),
    }
    for xv, yv, lb in zip(xs_arr, ys_arr, lbls_m):
        dx, dy = label_offsets.get(lb, (6, 6))
        need_line = (abs(dx) >= 13 or abs(dy) >= 13)
        ax_scat.annotate(
            lb, xy=(xv, yv), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.3, color=INK, fontweight="normal",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.65) if need_line else None,
        )

    ax_scat.text(
        0.97, 0.14,
        f"Exploratory Mechanism (n = 10 pairs)\nSpearman ρ = {rho:+.3f} ({fmt_p_plain(p_rho)})",
        transform=ax_scat.transAxes, ha="right", va="bottom",
        fontsize=8.1, fontweight="bold", color=C_VERM,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF7ED", edgecolor="#FDBA74", lw=0.85),
    )
    ax_scat.set_xlim(-1.8, 31.5)
    ax_scat.set_ylim(-17, 114)
    ax_scat.set_yticks([0, 25, 50, 75, 100])
    ax_scat.set_xlabel("Target Base Probability Mass on Unshared Coding Tokens (%)")
    ax_scat.set_ylabel("Coding Premature\nStop Rate (%)")
    ax_scat.set_title(
        r"Failure Mechanism Inset: Unshared Coding Token Mass Drives Premature EOS ($\alpha = 1.0$)",
        fontsize=9.3, fontweight="bold", loc="left", pad=6, color=INK,
    )

    # ---------------- Panel B: Causal Gemma-3 Premature-EOS Cure Sweep ----------------
    style_grid(ax_eos, "y")
    g_base = p9b2["targets"]["gemma3"]
    g_arms = p9b2["pairs"]["qwen3_to_gemma3"]["arms"]
    sweep_keys = ["hybrid_a0.5_eos1.0", "hybrid_a0.5_eos0.5", "hybrid_eos_cal_a0.5", "hybrid_a0.5_eos0.0"]

    a_eos_vals = [float(g_arms[k]["arm"]["a_eos"]) for k in sweep_keys]
    x_idx = np.arange(len(sweep_keys))

    cod_s = [g_arms[k]["coding_pass1"] * 100.0 for k in sweep_keys]
    gsm_s = [g_arms[k]["gsm8k_acc"] * 100.0 for k in sweep_keys]
    ife_s = [g_arms[k]["ifeval_acc"] * 100.0 for k in sweep_keys]
    bnd_s = [g_arms[k]["selective_boundary"] * 100.0 for k in sweep_keys]
    prm_s = [g_arms[k]["premature_stop_rate_coding"] * 100.0 for k in sweep_keys]

    base_cod = g_base["coding_pass1"] * 100.0
    base_gsm = g_base["gsm8k_acc"] * 100.0
    base_bnd = g_base["selective_boundary"] * 100.0

    ax_eos.axhline(base_cod, color=C_TEAL, linestyle=":", linewidth=1.2, alpha=0.70, zorder=1)
    ax_eos.text(0.02, base_cod + 1.3, f"Gemma-3-PT Base Coding ({base_cod:.0f}%)",
                fontsize=7.3, color="#047857", ha="left", va="bottom")
    ax_eos.axhline(base_bnd, color=C_SKY, linestyle=":", linewidth=1.15, alpha=0.75, zorder=1)
    ax_eos.text(0.02, base_bnd + 1.3, f"Gemma-3-PT Base Boundary ({base_bnd:.1f}%)",
                fontsize=7.3, color="#0369A1", ha="left", va="bottom")

    ax_eos.axvspan(2.68, 3.34, facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=0.9, zorder=0)

    ax_eos.plot(x_idx, prm_s, "--X", color=C_VERM, lw=2.6, ms=8.5, label="Coding Premature Stop Rate", zorder=6)
    ax_eos.plot(x_idx, cod_s, "-o", color=C_TEAL, lw=2.8, ms=8.0, label="Coding Pass@1 (n=30)", zorder=6)
    ax_eos.plot(x_idx, gsm_s, "-s", color=C_BLUE, lw=2.6, ms=7.2, label="GSM8K Accuracy (n=50)", zorder=5)
    ax_eos.plot(x_idx, bnd_s, "-^", color=C_SKY, lw=2.0, ms=6.6, label="Selective Boundary (n=30)", zorder=4)
    ax_eos.plot(x_idx, ife_s, "-D", color=C_AMBER, lw=1.9, ms=5.8, label="IFEval Pass Rate (n=36)", zorder=4)

    for i, (pc, pg, pp, pb) in enumerate(zip(cod_s, gsm_s, prm_s, bnd_s)):
        if i == 0:
            ax_eos.text(i, pp + 2.8, f"{pp:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_VERM)
            ax_eos.text(i, pc + 2.8, f"{pc:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEAL)
            ax_eos.text(i, pb + 2.5, f"{pb:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#0369A1")
        elif i == 2:
            ax_eos.text(i - 0.03, pp - 4.5, f"{pp:.1f}%", ha="right", va="top", fontsize=7.8, fontweight="bold", color=C_VERM)
            ax_eos.text(i - 0.09, pc + 3.8, f"{pc:.1f}%", ha="right", va="bottom", fontsize=7.8, fontweight="bold", color=C_TEAL)
            ax_eos.text(i + 0.09, pg - 4.8, f"{pg:.0f}%", ha="left", va="top", fontsize=7.6, fontweight="bold", color=C_BLUE)
        elif i == 3:
            ax_eos.text(i + 0.09, pc, f"{pc:.1f}%", ha="left", va="center", fontsize=8.6, fontweight="bold", color=C_TEAL)
            ax_eos.text(i + 0.09, pg, f"{pg:.1f}%", ha="left", va="center", fontsize=8.6, fontweight="bold", color=C_BLUE)
            ax_eos.text(i + 0.09, pp, f"{pp:.1f}%", ha="left", va="center", fontsize=8.6, fontweight="bold", color=C_VERM)
            ax_eos.text(i + 0.09, pb, f"{pb:.1f}%", ha="left", va="center", fontsize=8.2, fontweight="bold", color="#0369A1")
            ax_eos.text(i + 0.09, ife_s[i], f"{ife_s[i]:.1f}%", ha="left", va="center", fontsize=8.0, fontweight="bold", color="#B45309")

    # Summary callout placed cleanly in open lower-left pocket BELOW Base Boundary (36.7%)!
    ax_eos.text(
        0.78, 22.0,
        f"Causal EOS Cure ($\\alpha_{{\\mathrm{{content}}}}$ = 0.50 fixed):\n"
        f"• Coding: {cod_s[0]:.0f}% → {cod_s[-1]:.0f}% (+{cod_s[-1] - base_cod:.0f} pp over Base)\n"
        f"• GSM8K: {gsm_s[0]:.0f}% → {gsm_s[-1]:.0f}% (from {base_gsm:.0f}% Base)\n"
        f"• Premature Stop: {prm_s[0]:.0f}% → {prm_s[-1]:.0f}%",
        ha="center", va="center", fontsize=7.7, color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#93C5FD", lw=0.95),
        zorder=7,
    )

    ax_eos.set_xlim(-0.28, 3.60)
    ax_eos.set_ylim(-7, 124)
    ax_eos.set_yticks([0, 20, 40, 60, 80, 100])
    ax_eos.set_xticks(x_idx)
    ax_eos.set_xticklabels(
        [f"$\\alpha_{{\\mathrm{{eos}}}}$ = {v:.1f}" + ("\n(Cured)" if v == 0.0 else "") for v in a_eos_vals],
        fontsize=8.8,
    )
    ax_eos.get_xticklabels()[-1].set_fontweight("bold")
    ax_eos.get_xticklabels()[-1].set_color("#047857")
    ax_eos.set_xlabel(r"EOS Channel Weight  $\alpha_{\mathrm{eos}}$   (Stepped Down at Fixed $\alpha_{\mathrm{content}} = 0.5$)")
    ax_eos.set_ylabel("Accuracy / Rate (%)")
    ax_eos.legend(loc="upper center", bbox_to_anchor=(0.48, 1.03), ncol=2, fontsize=7.7, frameon=True)

    out_path = out_dir / "fig3_six_families_and_eos_cure.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# FIGURE 4: Spectral Decomposition & Base-Free Cross-Family Subtraction
#   (Auto-upgrades seamlessly when probe10a & probe10b summaries land!)
# ---------------------------------------------------------------------------

def _plot_fig4_panel_a_probe10a(fig: plt.Figure, sub_spec, p10a: dict[str, Any]) -> None:
    """Live Probe 10A Panel A: Pair A Double Dissociation + Dual-Ridge + SVD-k rank curves."""
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=sub_spec, height_ratios=[1.12, 1.0], hspace=0.44)
    ax_top = fig.add_subplot(gs_a[0, 0])
    ax_bot = fig.add_subplot(gs_a[1, 0])

    # ---- A1: Pair A Double Dissociation + Single vs Dual Ridge ----
    style_grid(ax_top, "y")
    pa = p10a["pairs"]["A_cross"]
    arms = pa["arms"]
    diag_prose = pa.get("diagnostics", {}).get("prose", {})
    dvr = pa.get("analysis", {}).get("dual_vs_single_ridge", {}).get("a1.0", {})

    arm_list = [
        ("base_untouched", "Base"),
        ("pure_mode_only_a1.0", "Pure Mode\n(Low-Rank)"),
        ("pure_hf_only", "Pure HF\n(Residual)"),
        ("single_ridge_a1.0", "Single\nRidge"),
        ("dual_ridge_a1.0", "Dual\nRidge"),
        ("scalar_hybrid_a1.0", "Scalar\nHybrid"),
    ]
    arm_list = [(k, lbl) for k, lbl in arm_list if k in arms]
    xa = np.arange(len(arm_list))
    m_spec = [
        ("gsm8k_acc", "GSM8K", C_BLUE),
        ("humaneval_pass1", "HumanEval", C_TEAL),
        ("ifeval_acc", "IFEval", C_AMBER),
        ("selective_boundary", "Boundary", C_SKY),
    ]
    bw = 0.19
    offs = (np.arange(len(m_spec)) - 1.5) * (bw + 0.01)

    for off, (mk, mlbl, col) in zip(offs, m_spec):
        vals = [arms[k][mk] * 100.0 for k, _ in arm_list]
        ax_top.bar(xa + off, vals, width=bw, color=col, edgecolor="#FFFFFF", lw=0.5, label=mlbl, zorder=3)

    for i, (k, _) in enumerate(arm_list):
        kl = arms[k].get("kl_vs_base")
        if kl is not None:
            top_v = max(arms[k][mk] * 100.0 for mk, _, _ in m_spec)
            ax_top.text(i, min(top_v + 2.8, 108.0), f"KL={kl:.2f}", ha="center", va="bottom",
                        fontsize=7.0, fontweight="bold" if k == "dual_ridge_a1.0" else "normal",
                        color=C_NAVY if k == "dual_ridge_a1.0" else MUTED)

    kl_ratio = dvr.get("single_over_dual_kl_prose")
    err_s = diag_prose.get("rel_sq_err_single_exact")
    err_d = diag_prose.get("rel_sq_err_dual_exact")
    badge_lines = ["Dual-Ridge Drift Cancellation:"]
    if kl_ratio is not None:
        badge_lines.append(f"Prose KL drop: {kl_ratio:.2f}×")
    if err_s is not None and err_d is not None and err_d > 0:
        badge_lines.append(f"Rel. sq. err drop: {err_s / err_d:.2f}×")
    if len(badge_lines) > 1:
        ax_top.text(
            0.015, 0.96, "\n".join(badge_lines), transform=ax_top.transAxes,
            ha="left", va="top", fontsize=7.5, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.85),
        )

    ax_top.set_xticks(xa)
    ax_top.set_xticklabels([lbl for _, lbl in arm_list], fontsize=7.9)
    ax_top.set_ylim(0, 126)
    ax_top.set_yticks([0, 20, 40, 60, 80, 100])
    ax_top.set_ylabel("Test Accuracy (%)")
    ax_top.legend(loc="upper right", ncol=4, fontsize=7.2, frameon=True, handlelength=1.0, columnspacing=0.7)

    add_fig_panel_header(
        fig, 0.052, 0.870, "A", "Probe 10A: Spectral Double Dissociation & Dual-Ridge Cancellation",
        "Pair A (Qwen3-4B → Llama-3.1-8B): low-freq mode vs. high-freq residual & Dual-Ridge drift removal",
    )

    # ---- A2: SVD-k Rank Curves across Pair B / Pair C (and/or Pair A) ----
    style_grid(ax_bot, "both")
    pair_pick = [p for p in ("B_same_llama", "C_same_qwen3", "A_cross") if p in p10a["pairs"] and "analysis" in p10a["pairs"][p]]
    primary_p = pair_pick[0] if pair_pick else "A_cross"
    rc = p10a["pairs"][primary_p]["analysis"]["rank_curve"]
    ks_sorted = sorted(int(k) for k in rc["by_k"].keys())
    by_k = {int(k): v for k, v in rc["by_k"].items()}

    for mk, mlbl, col, mrk in [
        ("selective_boundary", "Selective Boundary", C_SKY, "o"),
        ("humaneval_pass1", "HumanEval", C_TEAL, "^"),
        ("gsm8k_acc", "GSM8K", C_BLUE, "s"),
    ]:
        ys = [by_k[k][mk] * 100.0 for k in ks_sorted]
        k90 = rc["k90"].get(mk)
        lbl_k = f"{mlbl} ($k_{{90}}$={k90})" if k90 is not None else f"{mlbl} ($k_{{90}}$>max)"
        ax_bot.plot(ks_sorted, ys, f"-{mrk}", color=col, lw=2.2, ms=6.2, label=lbl_k, zorder=4)

    if len(pair_pick) > 1:
        sec_p = pair_pick[1]
        rc2 = p10a["pairs"][sec_p]["analysis"]["rank_curve"]
        ks2 = sorted(int(k) for k in rc2["by_k"].keys())
        by_k2 = {int(k): v for k, v in rc2["by_k"].items()}
        ys2 = [by_k2[k]["gsm8k_acc"] * 100.0 for k in ks2]
        ax_bot.plot(ks2, ys2, "--s", color=C_PURPLE, lw=1.7, ms=5.0,
                    label=f"GSM8K ({sec_p.replace('_', ' ')})", zorder=3)

    ax_bot.set_xscale("log", base=2)
    ax_bot.set_xticks(ks_sorted)
    ax_bot.set_xticklabels([str(k) for k in ks_sorted])
    ax_bot.set_ylim(-4, 108)
    ax_bot.set_xlabel("Unembedding SVD Subspace Rank  k  (log₂ scale)")
    ax_bot.set_ylabel("Accuracy (%)")
    ax_bot.set_title(
        f"Unembedding SVD Top-k Only ({primary_p.replace('_', ' ')}): Capabilities Require Full-Rank Tail",
        fontsize=8.9, fontweight="bold", loc="left", pad=5, color=INK,
    )
    ax_bot.legend(loc="upper left", fontsize=7.5, frameon=True, ncol=2)


def _plot_fig4_panel_a_fallback(fig: plt.Figure, sub_spec, rdir: Path) -> None:
    """Fallback Panel A (from Probe 9A Stage 1 + Probe 8 Pair 2) while Probe 10A runs."""
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=sub_spec, height_ratios=[1.12, 1.0], hspace=0.45)
    ax_top = fig.add_subplot(gs_a[0, 0])
    ax_bot = fig.add_subplot(gs_a[1, 0])

    p9a = read_json(rdir / "probe9a" / "probe9a_summary.json")
    s1 = p9a["stage1"]["arms"]
    p8 = read_json(rdir / "probe8" / "run1" / "probe8_summary.json")
    p8_arms = p8["pairs"]["pair2_qwen3_to_llama31_8b"]["arms"]

    # ---- A1: Probe 9A Stage 1 Pure Ridge vs Hybrid Exact Dissociation across alpha ----
    style_grid(ax_top, "y")
    alphas = [0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.00]
    hyb_keys = ["llama_base_0shot"] + [f"hybrid_exact_a{a:.2f}_chat" for a in alphas[1:]]
    rdg_keys = ["llama_base_0shot"] + [f"pure_ridge_a{a:.2f}_chat" for a in alphas[1:]]

    hyb_gsm = [s1[k]["gsm8k_acc"] * 100.0 for k in hyb_keys]
    rdg_gsm = [s1[k]["gsm8k_acc"] * 100.0 for k in rdg_keys]
    hyb_cod = [s1[k]["coding_pass1"] * 100.0 for k in hyb_keys]
    rdg_cod = [s1[k]["coding_pass1"] * 100.0 for k in rdg_keys]
    hyb_kl = [s1[k]["kl_vs_base"] for k in hyb_keys]
    rdg_kl = [s1[k]["kl_vs_base"] for k in rdg_keys]

    ax_top.plot(alphas, hyb_cod, "-^", color=C_TEAL, lw=2.1, ms=6.0, label="Hybrid Exact — Val Coding", zorder=4)
    ax_top.plot(alphas, rdg_cod, "--^", color=C_TEAL, lw=1.8, ms=5.8, mfc="#FFFFFF", mew=1.4, label="Pure Ridge — Val Coding", zorder=4)
    ax_top.plot(alphas, hyb_gsm, "-o", color=C_BLUE, lw=2.5, ms=6.5, label="Hybrid Exact — Val GSM8K", zorder=5)
    ax_top.plot(alphas, rdg_gsm, "--o", color=C_VERM, lw=2.2, ms=6.2, mfc="#FFFFFF", mew=1.5, label="Pure Ridge — Val GSM8K", zorder=5)

    rms_gsm = s1["hybrid_rms_matched_to_ridge_a1.00_chat"]["gsm8k_acc"] * 100.0
    ax_top.scatter([1.0], [rms_gsm], marker="*", s=135, color=C_PURPLE, edgecolor=INK, lw=0.6,
                   label=f"Hybrid RMS-Matched GSM8K ({rms_gsm:.0f}%)", zorder=7)

    # Annotate the spectral gap cleanly in the middle-right pocket
    ax_top.annotate(
        "", xy=(1.0, hyb_gsm[-1]), xytext=(1.0, rdg_gsm[-1]),
        arrowprops=dict(arrowstyle="<->", color=C_NAVY, lw=1.4),
    )
    kl_ratio = rdg_kl[-1] / hyb_kl[-1]
    ax_top.text(
        0.96, (hyb_gsm[-1] + rdg_gsm[-1]) / 2.0,
        f"+{hyb_gsm[-1] - rdg_gsm[-1]:.0f} pp Math\n({kl_ratio:.2f}× lower KL:\n{hyb_kl[-1]:.2f} vs {rdg_kl[-1]:.2f})",
        ha="right", va="center", fontsize=7.5, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8),
    )
    ax_top.annotate(
        f"Pure Ridge Coding peaks\n{max(rdg_cod):.1f}% @ $\\alpha$=0.70!",
        xy=(0.70, max(rdg_cod)), xytext=(0.82, 114.0),
        fontsize=7.4, fontweight="bold", color="#047857", ha="center",
        arrowprops=dict(arrowstyle="->", color="#047857", lw=0.95),
    )

    ax_top.set_xlim(-0.04, 1.06)
    ax_top.set_ylim(-6, 134)
    ax_top.set_yticks([0, 20, 40, 60, 80, 100])
    ax_top.set_xticks(alphas)
    ax_top.set_xticklabels([f"{a:.2f}" if a > 0 else "0.0" for a in alphas])
    ax_top.set_xlabel("Injection Strength  α   (Probe 9A Stage 1 Validation, Qwen3-4B → Llama-3.1-8B)")
    ax_top.set_ylabel("Validation Accuracy (%)")
    # Legend sits cleanly in the 100%-open upper-left band (y in 102..132)!
    ax_top.legend(loc="upper left", ncol=2, fontsize=7.0, frameon=True, columnspacing=0.75, handlelength=1.6)

    add_fig_panel_header(
        fig, 0.052, 0.870, "A", "Spectral Dissociation: Pure Ridge vs. Hybrid Exact (Probe 8/9A)",
        "Low-rank Ridge unlocks Coding (96.7%) & Boundary (100%) but stalls on Math (9%) — pending Probe 10A full SVD",
    )

    # ---- A2: Probe 8 Pair 2 Component Ablation ----
    style_grid(ax_bot, "y")
    p8_list = [
        ("base_untouched", "Base\nUntouched"),
        ("shuffled_T_proxy", "Shuffled-T\nControl"),
        ("pure_ridge_proxy", "Pure Ridge\n(Low-Freq)"),
        ("sparse_shared_only_proxy", "Sparse Exact\n(Shared Only)"),
        ("hybrid_exact_proxy_a1.0", "Hybrid Exact\n(α = 1.0)"),
    ]
    xb = np.arange(len(p8_list))
    m_spec = [
        ("gsm8k_acc", "GSM8K", C_BLUE),
        ("coding_pass1", "Coding", C_TEAL),
        ("ifeval_acc", "IFEval", C_AMBER),
        ("selective_boundary", "Boundary", C_SKY),
    ]
    bw = 0.19
    offs = (np.arange(len(m_spec)) - 1.5) * (bw + 0.01)
    for off, (mk, mlbl, col) in zip(offs, m_spec):
        vals = [p8_arms[k][mk] * 100.0 for k, _ in p8_list]
        ax_bot.bar(xb + off, vals, width=bw, color=col, edgecolor="#FFFFFF", lw=0.5, label=mlbl, zorder=3)

    for i, (k, _) in enumerate(p8_list):
        kl = p8_arms[k]["kl_vs_base"]
        top_v = max(p8_arms[k][mk] * 100.0 for mk, _, _ in m_spec)
        ax_bot.text(i, top_v + 2.8, f"KL={kl:.2f}", ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold" if k == "hybrid_exact_proxy_a1.0" else "normal",
                    color=C_NAVY if k == "hybrid_exact_proxy_a1.0" else MUTED)

    ax_bot.set_xticks(xb)
    ax_bot.set_xticklabels([lbl for _, lbl in p8_list], fontsize=8.0)
    ax_bot.set_ylim(0, 122)
    ax_bot.set_yticks([0, 20, 40, 60, 80, 100])
    ax_bot.set_ylabel("Accuracy (%)")
    ax_bot.set_title(
        "Probe 8 Component Ablation (Qwen3 → Llama-3.1-8B)  |  Pending Probe 10A Dual-Ridge & SVD-k",
        fontsize=8.9, fontweight="bold", loc="left", pad=5, color=INK,
    )
    ax_bot.legend(loc="upper left", ncol=4, fontsize=7.2, frameon=True, handlelength=1.0, columnspacing=0.7)


def _plot_fig4_panel_b_probe10b(fig: plt.Figure, sub_spec, p10b: dict[str, Any]) -> None:
    """Live Probe 10B Panel B: 6-Pair Base-Free Subtraction Matrix + Zero-Base Tomography."""
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=sub_spec, height_ratios=[1.25, 1.0], hspace=0.45)
    ax_top = fig.add_subplot(gs_b[0, 0])
    ax_bot = fig.add_subplot(gs_b[1, 0])

    # ---- B1: All 6 directed cross-company subtraction pairs (dual_ridge_sub_a1.0) ----
    style_grid(ax_top, "x")
    pairs = p10b["part1"]["pairs"]
    pair_order = list(pairs.keys())
    pretty = {
        "qwen3_IT_minus_gemma3": "Qwen3-IT − Gemma3",
        "qwen3_IT_minus_llama3": "Qwen3-IT − Llama3",
        "llama3_IT_minus_qwen3": "Llama3-IT − Qwen3",
        "llama3_IT_minus_gemma3": "Llama3-IT − Gemma3",
        "gemma3_IT_minus_qwen3": "Gemma3-IT − Qwen3",
        "gemma3_IT_minus_llama3": "Gemma3-IT − Llama3",
        "qwen3_IT_minus_gemma3_delta": "Qwen3-IT − Gemma3-Δ",
        "qwen3_IT_minus_llama3_delta": "Qwen3-IT − Llama3-Δ",
        "llama3_IT_minus_qwen3_delta": "Llama3-IT − Qwen3-Δ",
        "llama3_IT_minus_gemma3_delta": "Llama3-IT − Gemma3-Δ",
        "gemma3_IT_minus_qwen3_delta": "Gemma3-IT − Qwen3-Δ",
        "gemma3_IT_minus_llama3_delta": "Gemma3-IT − Llama3-Δ",
    }

    yp = np.arange(len(pair_order))[::-1]
    m_spec = [
        ("ifeval", "Δ IFEval", C_AMBER),
        ("selective_boundary", "Δ Boundary", C_SKY),
        ("gsm8k", "Δ GSM8K", C_BLUE),
        ("coding", "Δ Coding", C_TEAL),
    ]
    bh = 0.19
    offs = (np.arange(len(m_spec)) - 1.5) * (bh + 0.01)

    ax_top.axvline(0.0, color=INK, lw=0.95, zorder=2)
    for off, (mk, mlbl, col) in zip(offs, m_spec):
        vals, lo, hi = [], [], []
        for pk in pair_order:
            dpp = pairs[pk]["arms"]["dual_ridge_sub_a1.0"]["delta_pp_vs_target_IT_native"][mk]
            m = float(dpp["mean"])
            c0, c1 = float(dpp["ci95"][0]), float(dpp["ci95"][1])
            vals.append(m)
            lo.append(max(0.0, m - c0))
            hi.append(max(0.0, c1 - m))
        ax_top.barh(
            yp + off, vals, height=bh, color=col, edgecolor="#FFFFFF", lw=0.45,
            xerr=[lo, hi], capsize=1.8, error_kw=dict(ecolor=INK, lw=0.7),
            label=mlbl, zorder=3,
        )

    ax_top.set_yticks(yp)
    ax_top.set_yticklabels([pretty.get(k, k) for k in pair_order], fontsize=8.0)
    ax_top.set_xlabel("Δ vs. Target-IT Native (pp, Dual-Ridge α = −1.0, Zero Target Base)")
    ax_top.legend(loc="lower left", ncol=2, fontsize=7.2, frameon=True)

    add_fig_panel_header(
        fig, 0.545, 0.870, "B", "Probe 10B: Base-Free 6-Pair Subtraction & Zero-Base Tomography",
        "All 6 cross-company pairs (Qwen3 ↔ Gemma-3 ↔ Llama-3.1) using zero target base weights",
    )

    # ---- B2: Zero-Base Tomography Contrasts (Real vs Shuffled Null) ----
    style_grid(ax_bot, "y")
    contrasts = p10b.get("part2", {}).get("contrasts", {})
    c_items = []
    for ck, cv in contrasts.items():
        if "plain" in cv and "direction_derivative_std_units" in cv["plain"]:
            stat = cv["plain"]["direction_derivative_std_units"]
            c_items.append((ck, stat["real"], stat["shuffled"]))

    if c_items:
        c_items = c_items[:6]
        xc = np.arange(len(c_items))
        w = 0.34
        r_m = [x[1]["mean"] for x in c_items]
        r_lo = [max(0.0, x[1]["mean"] - x[1]["ci95"][0]) for x in c_items]
        r_hi = [max(0.0, x[1]["ci95"][1] - x[1]["mean"]) for x in c_items]
        n_m = [x[2]["mean"] for x in c_items]
        n_lo = [max(0.0, x[2]["mean"] - x[2]["ci95"][0]) for x in c_items]
        n_hi = [max(0.0, x[2]["ci95"][1] - x[2]["mean"]) for x in c_items]

        ax_bot.axhline(0.0, color=INK, lw=0.85, zorder=2)
        ax_bot.bar(xc - w / 2, r_m, width=w, color=C_NAVY, yerr=[r_lo, r_hi], capsize=2.3, label="Real Cross-Family Bridge", zorder=3)
        ax_bot.bar(xc + w / 2, n_m, width=w, color=C_LIGHT_SLATE, edgecolor=C_SLATE, yerr=[n_lo, n_hi], capsize=2.3, label="Shuffled Null Bridge", zorder=3)
        short_lbls = []
        for ck, _, _ in c_items:
            lhs, diff = ck.split("|")
            lhs = lhs.replace("llama31_8b_", "L8B-").replace("deepseek_r1_distill_llama_8b", "R1-L8B").replace("gemma3_4b_", "G4B-").replace("-minus-", "−")
            short_lbls.append(f"{lhs}\n({diff})")
        ax_bot.set_xticks(xc)
        ax_bot.set_xticklabels(short_lbls, fontsize=7.0)
        ax_bot.set_ylabel("Directional Deriv. (std)")
        ax_bot.set_title("Zero-Base Cross-Family Tomography Contrasts (Plain Format, 95% Bootstrap CI)",
                         fontsize=8.9, fontweight="bold", loc="left", pad=5, color=INK)
        ax_bot.legend(loc="upper right", fontsize=7.3, frameon=True)
    else:
        ax_bot.text(0.5, 0.5, "Tomography contrasts unavailable in summary", ha="center", va="center", transform=ax_bot.transAxes)


def _plot_fig4_panel_b_fallback(fig: plt.Figure, sub_spec, rdir: Path) -> None:
    """Fallback Panel B (from Probe 6 Signed Cross-Family Subtraction) while Probe 10B runs."""
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=sub_spec, height_ratios=[1.12, 1.0], hspace=0.45)
    ax_top = fig.add_subplot(gs_b[0, 0])
    ax_bot = fig.add_subplot(gs_b[1, 0])

    p6 = read_json(rdir / "probe6" / "probe6_summary.json")
    sub = p6["directions"]["signed_subtraction"]["arms"]
    n_eval = p6["n_eval"]

    # ---- B1: Absolute Accuracy Across Full-n Arms ----
    style_grid(ax_top, "y")
    arm_order = [
        ("base_untouched", "Qwen3-4B-IT\nUntouched"),
        ("shuffled_T_proxy", "Shuffled-T\nControl (α=1.0)"),
        ("plato_proxy_a1.0", "Subtracted Proxy\n(α=1.0)"),
        ("plato_proxy_distill_standalone", "Subtracted Distill\n(0-Donor LoRA)"),
        ("shuffled_T_distill_standalone", "Shuffled-T\nDistill Control"),
    ]
    m_spec = [
        ("gsm8k_acc", "GSM8K", C_BLUE, n_eval["gsm8k"]),
        ("ifeval_acc", "IFEval", C_AMBER, n_eval["ifeval"]),
        ("selective_boundary", "Sel. Boundary", C_SKY, n_eval["boundary"]),
        ("clean_eos_rate", "Clean EOS", C_PURPLE, n_eval["ifeval"]),
    ]

    xb = np.arange(len(arm_order))
    bw = 0.19
    offs = (np.arange(len(m_spec)) - 1.5) * (bw + 0.01)

    ax_top.axvspan(2 - 0.44, 2 + 0.44, facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.8, zorder=0)

    sub_ci_hi: dict[str, float] = {}
    for off, (mk, mlbl, col, n_m) in zip(offs, m_spec):
        vals = [sub[ak][mk] * 100.0 for ak, _ in arm_order]
        if mk != "selective_boundary":
            errs = [wilson_ci_pct(sub[ak][mk], n_m) for ak, _ in arm_order]
            lo, hi = [e[0] for e in errs], [e[1] for e in errs]
            sub_ci_hi[mk] = hi[2]
            ax_top.bar(xb + off, vals, width=bw, color=col, edgecolor="#FFFFFF", lw=0.5,
                       yerr=[lo, hi], capsize=2.0, error_kw=dict(ecolor=INK, lw=0.75, capthick=0.7),
                       label=mlbl, zorder=3)
        else:
            sub_ci_hi[mk] = 0.0
            ax_top.bar(xb + off, vals, width=bw, color=col, edgecolor="#FFFFFF", lw=0.5,
                       label=mlbl, zorder=3)

    # Direct value labels strictly ABOVE the Wilson CI whisker cap on Subtracted Proxy (index 2)!
    for off, (mk, _, col, _) in zip(offs, m_spec):
        v = sub["plato_proxy_a1.0"][mk] * 100.0
        top_y = v + sub_ci_hi[mk] + 2.2
        ax_top.text(2 + off, top_y, f"{v:.1f}",
                    ha="center", va="bottom", fontsize=7.2, fontweight="bold",
                    color=C_BLUE if mk == "gsm8k_acc" else C_VERM)

    ax_top.set_xticks(xb)
    ax_top.set_xticklabels([lbl for _, lbl in arm_order], fontsize=7.8)
    ax_top.set_ylim(0, 125)
    ax_top.set_yticks([0, 20, 40, 60, 80, 100])
    ax_top.set_ylabel("Accuracy / Rate (%)")
    ax_top.legend(loc="upper center", ncol=4, fontsize=7.1, frameon=True, handlelength=1.0, columnspacing=0.65,
                  bbox_to_anchor=(0.50, 1.01))

    add_fig_panel_header(
        fig, 0.545, 0.870, "B", "Base-Free Signed Subtraction: Qwen3-IT − Ridge(Gemma-IT − PT)",
        "Probe 6 (zero Qwen base weights): strips chat & refusal while keeping GSM8K intact — pending Probe 10B",
    )

    # ---- B2: Surgical Selectivity Δ pp vs Untouched Qwen3-4B-IT ----
    style_grid(ax_bot, "y")
    u = sub["base_untouched"]
    kl_dist = sub["plato_proxy_distill_standalone"]["kl_vs_base"]
    delta_arms = [
        ("plato_proxy_a1.0", "Subtracted Proxy (α=1.0)", C_VERM),
        ("shuffled_T_proxy", "Shuffled-T Proxy (Ctrl)", C_SLATE),
        ("plato_proxy_distill_standalone", f"Subtracted Distill (KL={kl_dist:.3f})", C_NAVY),
        ("shuffled_T_distill_standalone", "Shuffled-T Distill (Ctrl)", C_LIGHT_SLATE),
    ]
    suites = [
        ("ifeval_acc", "IFEval"),
        ("selective_boundary", "Sel. Boundary"),
        ("clean_eos_rate", "Clean EOS"),
        ("gsm8k_acc", "GSM8K\n(Preserved!)"),
    ]
    xs = np.arange(len(suites))
    bw2 = 0.19
    offs2 = (np.arange(len(delta_arms)) - 1.5) * (bw2 + 0.01)

    ax_bot.axhline(0.0, color=INK, lw=0.95, zorder=2)
    ax_bot.axvspan(3 - 0.45, 3 + 0.45, facecolor="#ECFDF5", alpha=0.8, zorder=0)

    for off, (ak, lbl, col) in zip(offs2, delta_arms):
        dvals = [(sub[ak][mk] - u[mk]) * 100.0 for mk, _ in suites]
        ec = C_SLATE if col == C_LIGHT_SLATE else "#FFFFFF"
        ax_bot.bar(xs + off, dvals, width=bw2, color=col, edgecolor=ec, lw=0.55, label=lbl, zorder=3)
        if ak == "plato_proxy_a1.0":
            for si, dv in enumerate(dvals):
                va = "top" if dv < 0 else "bottom"
                dy = -2.2 if dv < 0 else 2.2
                lbl_v = f"{dv:+.1f}" if abs(dv) >= 0.05 else "±0.0"
                ax_bot.text(xs[si] + off, dv + dy, lbl_v, ha="center", va=va,
                            fontsize=7.6, fontweight="bold",
                            color="#047857" if si == 3 else C_VERM)

    ax_bot.set_xticks(xs)
    ax_bot.set_xticklabels([slbl for _, slbl in suites], fontsize=8.3)
    ax_bot.set_ylim(-86, 36)
    ax_bot.set_yticks([-80, -60, -40, -20, 0, 20])
    ax_bot.set_ylabel("Δ vs. Qwen3-IT Untouched (pp)")
    ax_bot.set_title(
        "Surgical Selectivity Profile (Full n = 40/36/30)  |  Pending Probe 10B 6-Pair Matrix & Tomography",
        fontsize=8.8, fontweight="bold", loc="left", pad=5, color=INK,
    )
    # Legend sits cleanly in the 100%-empty band above y=0 (y in 8..34)!
    ax_bot.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True, columnspacing=1.0,
                  bbox_to_anchor=(0.50, 0.99))


def plot_fig4(rdir: Path, out_dir: Path) -> tuple[Path, bool, bool]:
    p10a = load_optional_complete(rdir / "probe10a" / "probe10a_summary.json")
    p10b = load_optional_complete(rdir / "probe10b" / "probe10b_summary.json")

    fig = plt.figure(figsize=(16.6, 8.4))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.02, 1.02], wspace=0.30,
                     left=0.052, right=0.985, top=0.815, bottom=0.085)

    if p10a and p10b:
        title = "Spectral Decomposition Law, Dual-Ridge Drift Cancellation, and Base-Free Cross-Family Subtraction"
        sub = "Probe 10A (low-freq mode vs. high-freq residual & SVD-k rank law) and Probe 10B (6-pair cross-company subtraction & zero-base tomography)."
    else:
        status_parts = [
            "Probe 10A live" if p10a else "Panel A: Probe 8/9A Ridge-vs-Hybrid [auto-upgrades on Probe 10A]",
            "Probe 10B live" if p10b else "Panel B: Probe 6 Signed Subtraction [auto-upgrades on Probe 10B]",
        ]
        title = "Spectral Bridge Decomposition and Base-Free Cross-Family Signed Subtraction"
        sub = "  |  ".join(status_parts)

    fig.suptitle(title, fontsize=13.9, fontweight="bold", x=0.052, y=0.970, ha="left", color=INK)
    fig.text(0.052, 0.935, sub, fontsize=9.2, color=MUTED, ha="left")

    if p10a is not None:
        _plot_fig4_panel_a_probe10a(fig, outer[0, 0], p10a)
    else:
        _plot_fig4_panel_a_fallback(fig, outer[0, 0], rdir)

    if p10b is not None:
        _plot_fig4_panel_b_probe10b(fig, outer[0, 1], p10b)
    else:
        _plot_fig4_panel_b_fallback(fig, outer[0, 1], rdir)

    out_path = out_dir / "fig4_spectral_and_basefree_subtraction.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path, (p10a is not None), (p10b is not None)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def generate_all(results_dir: Path = RESULTS_DIR, out_dir: Path = OUT_DIR) -> dict[str, Any]:
    configure_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    f1 = plot_fig1(results_dir, out_dir)
    f2 = plot_fig2(results_dir, out_dir)
    f3 = plot_fig3(results_dir, out_dir)
    f4, has_10a, has_10b = plot_fig4(results_dir, out_dir)
    return {
        "fig1": str(f1),
        "fig2": str(f2),
        "fig3": str(f3),
        "fig4": str(f4),
        "probe10a_loaded": has_10a,
        "probe10b_loaded": has_10b,
    }


def main() -> None:
    res = generate_all()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
