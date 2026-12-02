#!/usr/bin/env python3
"""Publication-Grade 300-DPI Figure Architect for U1 (`studies/attribution_leakage/`).

100% disk-driven from saved `summary.json` and `per_item.jsonl` files (zero hardcoded or
invented numbers). Renders:

  - Figure 1 (`fig1_theorem1_bessel_and_leakage.png`):
      Panel A: Exact Theorem 1* Bessel-K0 + Sigma_W zero-free-parameter cosine fit
               (`pred_cos` vs `emp_cos_q2pi` and `emp_cos_pure_noise`, `n=48`).
      Panel B: Pure-noise directional leakage (`odd_z_tilde_gold +/- SE`) across all 8
               selectors on Llama-3.1-8B L16 (`sae_8x` & `sae_32x`, `k=64`) + Case-B
               midpoint RelP check.
      Panel C: Raw unrescaled ranking inversion (`w_down_svd / SAE`, zero norm-matching)
               and de-confounded `adv_{Q2Pi}` sign flip (`k=256`).

  - Figure 2 (`fig2_c8_rademacher_and_gemma131k_twosite.png`):
      Panel A: C8 Paired Rademacher dissection on `resid_post` `pure_noise` (`k=64`,
               Llama-3.1-8B L16 `sae_8x` & Gemma-2-9B L10 `sae_131k`).
      Panel B: Two-Site Basis Law at 131,072 width (Gemma-2-9B L10 `mlp_out` vs
               `resid_post`, blind `|Delta c|`, `k in {16, 64, 256}`).
      Panel C: AtP destroys the Two-Site Law on Gemma-2-9B L10 (`131k` SAE, `k=256`).

  - Figure 3 (`fig3_transcoders_3paradigms_moe.png`) [auto-rendered if Stage-1A / Stage-2 exist]:
      Cross-paradigm comparison across Dense SwiGLU + LXTC Transcoders (Llama-3.1-8B +
      `fp32_anchor` parity inset), Dense GeGLU + Transcoders (Gemma-2-2B), and 128E Sparse
      MoE (Qwen3-30B-A3B `1.05M` SAE vs Native MoE Neurons vs `W_down` SVD).

  - Figure 4 (`fig4_multilayer_sva_ioi_circuits.png`) [auto-rendered if Stage-1B exists]:
      5-layer `SVA` & `MIB IOI` multi-layer faithfulness (`F_LD`, `F_KL`, `CPR`, `CPR_odd`)
      contrasting circular per-item / in-sample attribution vs strictly held-out
      `prompt_split` and label-free cures across Native Neurons, SAEs, Transcoders,
      `Q_{2Pi}`, and `pure_noise`.

Usage:
    python3 -m studies.attribution_leakage.render_u1_figures
    python3 studies/attribution_leakage/render_u1_figures.py \\
        --stage0-dir results/attribution_leakage/stage0_v2 \\
        --out-dir studies/attribution_leakage/figures
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


# ===========================================================================
# 1. Publication Palette (Okabe-Ito / Paul Tol) & Matplotlib Styling
# ===========================================================================

PALETTE: dict[str, str] = {
    "blue": "#0072B2",       # Primary SAE / Q2 / native highlight
    "sky": "#56B4E9",        # Secondary / postnorm_lin / SAE-32x cure
    "teal": "#009E73",       # Cures / Native neurons (SwiGLU / GeGLU / MoE)
    "vermilion": "#D55E00",  # Leaking selectors / AtP / odd leakage
    "coral": "#E88B5A",      # Secondary leaking bar (SAE-32x leaking)
    "crimson": "#A61C1C",    # Severe inversion / IG-10 highlight
    "amber": "#E69F00",      # Even-order disruption / RelP no-AH
    "purple": "#CC79A7",     # RelP AH / W_down SVD in scatter
    "indigo": "#332288",     # Transcoder highlight
    "slate": "#64748B",      # SVD / PCA baseline
    "charcoal": "#1F2937",   # Primary ink
    "muted": "#4B5563",      # Secondary ink
    "grid": "#E5E7EB",       # Subtle gridline
    "band_null": "#E2E8F0",  # Null noise band
    "band_warn": "#FEE2E2",  # Subtle alert shading
    "band_safe": "#DCFCE7",  # Subtle cure shading
}

SELECTOR_LABELS: dict[str, str] = {
    "ig_10": "IG-10",
    "atp_signed": "AtP (signed)",
    "relp_1bwd_no_ah": "RelP (no-AH)",
    "relp_1bwd_ah": "RelP (AH)",
    "atp_unsigned": "AtP (|g|)",
    "prompt_split": "Prompt-Split",
    "unsup_jlens": "Unsup. J-Lens",
    "blind": "Blind |Δc|",
    "atp_insample": "AtP (in-sample)",
    "atp_prompt_split": "AtP (held-out)",
    "relp_insample": "RelP (in-sample)",
    "relp_prompt_split": "RelP (held-out)",
    "ig10_prompt_split": "IG-10 (held-out)",
}

SELECTOR_SHORT: dict[str, str] = {
    "blind": "Blind",
    "unsup_jlens": "J-Lens",
    "prompt_split": "Split",
    "atp_unsigned": "|AtP|",
    "relp_1bwd_ah": "RelP\nAH",
    "relp_1bwd_no_ah": "RelP\nno-AH",
    "atp_signed": "AtP",
    "ig_10": "IG-10",
}

BASIS_LABELS: dict[str, str] = {
    "sae_8x": "SAE-8× (32k)",
    "sae_32x": "SAE-32× (131k)",
    "sae_131k": "SAE-131k (32×)",
    "sae_16k": "SAE-16k",
    "transcoder_8x": "Transcoder-8×",
    "transcoder_32x": "Transcoder-32×",
    "transcoder_16k": "Transcoder-16k",
    "swiglu_mlp": "SwiGLU MLP",
    "geglu_mlp_exact_prenorm": "GeGLU (exact)",
    "geglu_mlp_postnorm_lin": "GeGLU (postnorm)",
    "w_down_svd": r"$W_{\mathrm{down}}$ SVD",
    "resid_pca_svd": "Resid PCA/SVD",
    "moe_sae_1M": "MoE SAE-1.05M",
    "moe_native_neurons": "MoE Native (98k)",
}


def apply_publication_style() -> None:
    """Configure crisp NeurIPS/ICML matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.85,
            "axes.labelcolor": PALETTE["charcoal"],
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.color": PALETTE["charcoal"],
            "ytick.color": PALETTE["charcoal"],
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#D1D5DB",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _clean_ax(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color=PALETTE["grid"], linestyle="-", linewidth=0.65, zorder=0)


def _place_aligned_badges(
    fig: plt.Figure,
    items: Sequence[tuple[plt.Axes, str, float]],
    *,
    y_offset: float = 0.032,
) -> None:
    """Place bold panel badges (`A`, `B`, `C`) at a single razor-aligned figure y-coordinate."""
    fig.canvas.draw()
    top_y = max(ax.get_position().y1 for ax, _, _ in items) + y_offset
    for ax, letter, x_shift in items:
        bbox = ax.get_position()
        fig.text(
            bbox.x0 + x_shift,
            top_y,
            letter,
            fontsize=14.0,
            fontweight="bold",
            color=PALETTE["charcoal"],
            va="bottom",
            ha="left",
        )


# ===========================================================================
# 2. Disk-Driven Data Loading & Exact Statistical Utilities
# ===========================================================================


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def load_summary(results_dir: Path) -> dict[str, Any]:
    sp = results_dir / "summary.json"
    if not sp.is_file():
        raise FileNotFoundError(f"Missing summary.json at {sp}")
    return json.loads(sp.read_text(encoding="utf-8"))


def index_cells(summary: Mapping[str, Any]) -> dict[tuple[Any, ...], Mapping[str, Any]]:
    idx: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for c in summary.get("cells") or []:
        if not isinstance(c, Mapping):
            continue
        key = (
            str(c["model"]),
            int(c["layer"]),
            str(c["site"]),
            str(c["regime"]),
            str(c["basis"]),
            str(c["selector"]),
            int(c["k"]),
            str(c["variant"]),
        )
        idx[key] = c
    return idx


def load_per_item_subset(
    results_dir: Path,
    needed_keys: set[tuple[Any, ...]],
) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    """Stream `per_item.jsonl` and retain only rows matching `needed_keys` (fast & low-RAM)."""
    jl = results_dir / "per_item.jsonl"
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    if not jl.is_file() or not needed_keys:
        return grouped
    with jl.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            key = (
                str(r["model"]),
                int(r["layer"]),
                str(r["site"]),
                str(r["regime"]),
                str(r["basis"]),
                str(r["selector"]),
                int(r["k"]),
                str(r["variant"]),
            )
            if key in needed_keys:
                grouped[key].append(r)
    for k in grouped:
        grouped[k].sort(key=lambda row: int(row["item_idx"]))
    return grouped


def paired_diff_stats(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    metric: str,
) -> tuple[float, float, float]:
    """Compute exact paired `(mean_diff, se_diff, p_value)` for `a[metric] - b[metric]`."""
    if not rows_a or len(rows_a) != len(rows_b):
        return float("nan"), float("nan"), float("nan")
    xa = np.asarray([float(r[metric]) for r in rows_a], dtype=np.float64)
    xb = np.asarray([float(r[metric]) for r in rows_b], dtype=np.float64)
    d = xa - xb
    mean_d = float(np.mean(d))
    se_d = float(np.std(d, ddof=1) / math.sqrt(d.size)) if d.size > 1 else 0.0
    if d.size > 1 and np.std(d, ddof=1) > 0:
        _, pval = stats.ttest_rel(xa, xb)
        p = float(pval)
    else:
        p = 1.0
    return mean_d, se_d, p


def compute_r2_mae(y_true: Sequence[float], y_pred: Sequence[float]) -> tuple[float, float, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    mae = float(np.mean(np.abs(yt - yp)))
    r = float(np.corrcoef(yt, yp)[0, 1]) if yt.size > 1 else float("nan")
    return r2, mae, r


def _fmt_p(p: float) -> str:
    if not math.isfinite(p):
        return "p = N/A"
    if p < 1e-12:
        return r"$p < 10^{-12}$"
    if p < 1e-3:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10.0**exp)
        return rf"$p = {mant:.2f}\times 10^{{{exp}}}$"
    if p < 0.01:
        return f"$p = {p:.4f}$"
    return f"$p = {p:.3f}$"


def _fmt_sigma(val: float, se: float) -> str:
    if not (_is_finite(val) and _is_finite(se)) or float(se) <= 1e-12:
        return ""
    z = float(val) / float(se)
    return f"{z:+.1f}σ"


def _find_model(cells: Sequence[Mapping[str, Any]], substr: str) -> str:
    for c in cells:
        m = str(c.get("model", ""))
        if substr.lower() in m.lower():
            return m
    raise KeyError(f"Could not find model matching {substr!r} in summary cells")


def _save_fig(fig: plt.Figure, out_path: Path, *, dpi: int, emit_pdf: bool) -> list[Path]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
    saved.append(out_path)
    if emit_pdf:
        pdf_path = out_path.with_suffix(".pdf")
        fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.14)
        saved.append(pdf_path)
    plt.close(fig)
    return saved


# ===========================================================================
# 3. Figure 1: Theorem 1* Bessel-K0 Fit, Pure-Noise Leakage, & Raw Inversion
# ===========================================================================


def render_figure1(
    stage0_dir: Path,
    out_dir: Path,
    *,
    dpi: int = 300,
    emit_pdf: bool = False,
) -> list[Path]:
    summary = load_summary(stage0_dir)
    cells = summary["cells"]
    idx = index_cells(summary)
    llama = _find_model(cells, "llama")

    # Pre-fetch per_item rows needed for exact paired SEs on Panel C (adv_Q2 at k=256)
    sel_order_c = [
        "blind",
        "unsup_jlens",
        "prompt_split",
        "atp_unsigned",
        "relp_1bwd_ah",
        "relp_1bwd_no_ah",
        "atp_signed",
        "ig_10",
    ]
    needed_keys: set[tuple[Any, ...]] = set()
    for b in ("sae_8x", "sae_32x"):
        for sel in sel_order_c:
            needed_keys.add((llama, 16, "mlp_out", "in_dist_cf", b, sel, 256, "native"))
            needed_keys.add((llama, 16, "mlp_out", "in_dist_cf", b, sel, 256, "q2pi_D_norm_matched"))
    pi_map = load_per_item_subset(stage0_dir, needed_keys)

    fig = plt.figure(figsize=(18.4, 5.55))
    outer = gridspec.GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.05, 1.32, 1.22],
        wspace=0.31,
    )

    # -----------------------------------------------------------------------
    # Panel A: Exact Theorem 1* Bessel-K0 + Sigma_W Fit (n=48)
    # -----------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0, 0])
    _clean_ax(ax_a, grid_axis="both")

    t1_entries = summary["theorem1_star"]["entries"]
    pred_all = [float(e["pred_cos"]) for e in t1_entries]
    q2_all = [float(e["emp_cos_q2pi"]) for e in t1_entries]
    pn_all = [float(e["emp_cos_pure_noise"]) for e in t1_entries]
    r2_q2, mae_q2, _ = compute_r2_mae(q2_all, pred_all)
    r2_pn, mae_pn, _ = compute_r2_mae(pn_all, pred_all)

    basis_colors = {
        "sae_8x": PALETTE["blue"],
        "sae_32x": PALETTE["teal"],
        "swiglu_mlp": PALETTE["amber"],
        "w_down_svd": PALETTE["purple"],
    }
    sel_markers = {
        "atp_signed": "o",
        "ig_10": "s",
        "relp_1bwd_no_ah": "^",
        "relp_1bwd_ah": "D",
    }

    lim_hi = max(max(pred_all), max(q2_all), max(pn_all)) * 1.10
    lim_hi = max(0.39, round(lim_hi + 0.005, 2))
    ax_a.plot([0.0, lim_hi], [0.0, lim_hi], linestyle="--", color="#374151", lw=1.25, zorder=2)

    for ent in t1_entries:
        b = str(ent["basis"])
        sel = str(ent["selector"])
        col = basis_colors.get(b, PALETTE["slate"])
        mk = sel_markers.get(sel, "o")
        xp = float(ent["pred_cos"])
        yq2 = float(ent["emp_cos_q2pi"])
        ypn = float(ent["emp_cos_pure_noise"])
        # Open marker for pure_noise
        ax_a.scatter(
            xp,
            ypn,
            s=52,
            marker=mk,
            facecolors="none",
            edgecolors=col,
            linewidths=1.25,
            alpha=0.88,
            zorder=3,
        )
        # Solid marker for Q_2Pi
        ax_a.scatter(
            xp,
            yq2,
            s=42,
            marker=mk,
            facecolors=col,
            edgecolors="white",
            linewidths=0.45,
            alpha=0.95,
            zorder=4,
        )

    ax_a.set_xlim(0.0, lim_hi)
    ax_a.set_ylim(0.0, lim_hi)
    ax_a.set_aspect("equal", adjustable="box")
    ax_a.set_xlabel(r"Theorem 1* Predicted $\widehat{\cos}(\Delta \tilde{x}, g_{\mathrm{eval}})$")
    ax_a.set_ylabel(r"Empirical $\cos(\Delta \tilde{x}, g_{\mathrm{eval}})$")
    ax_a.set_title(r"Theorem 1*: Bessel-$K_0$ + $\Sigma_W$ Cosine Fit ($n=48$)", pad=10)

    # Fit stats callout in upper-left empty triangle
    stats_text = (
        f"$Q_{{2\\Pi}}$ (solid):  $R^2 = {r2_q2:.4f}$  (MAE $= {mae_q2:.4f}$)\n"
        f"Pure noise (open):  $R^2 = {r2_pn:.4f}$  (MAE $= {mae_pn:.4f}$)\n"
        f"Zero free parameters ($n = {len(t1_entries)}$ cells)"
    )
    ax_a.text(
        0.035,
        0.965,
        stats_text,
        transform=ax_a.transAxes,
        fontsize=7.9,
        va="top",
        ha="left",
        color=PALETTE["charcoal"],
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
        zorder=6,
    )

    # Compact two-column legend in lower-right empty triangle
    leg_handles = [
        mlines.Line2D([], [], color="none", marker="o", ms=6, mfc=basis_colors["sae_8x"], mec="none", label="SAE-8×"),
        mlines.Line2D([], [], color="none", marker="o", ms=6, mfc=basis_colors["sae_32x"], mec="none", label="SAE-32×"),
        mlines.Line2D([], [], color="none", marker="o", ms=6, mfc=basis_colors["swiglu_mlp"], mec="none", label="SwiGLU"),
        mlines.Line2D([], [], color="none", marker="o", ms=6, mfc=basis_colors["w_down_svd"], mec="none", label=r"$W_{\mathrm{down}}$ SVD"),
        mlines.Line2D([], [], color="none", marker="o", ms=5.5, mfc="#374151", mec="none", label="AtP"),
        mlines.Line2D([], [], color="none", marker="s", ms=5.5, mfc="#374151", mec="none", label="IG-10"),
        mlines.Line2D([], [], color="none", marker="^", ms=5.8, mfc="#374151", mec="none", label="RelP no-AH"),
        mlines.Line2D([], [], color="none", marker="D", ms=5.2, mfc="#374151", mec="none", label="RelP AH"),
    ]
    ax_a.legend(
        handles=leg_handles,
        loc="lower right",
        ncol=2,
        fontsize=7.3,
        handletextpad=0.3,
        columnspacing=0.75,
        borderpad=0.45,
        framealpha=0.95,
    )

    # -----------------------------------------------------------------------
    # Panel B: Pure-Noise Leakage Across All 8 Selectors (Llama L16, k=64)
    # -----------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[0, 1])
    _clean_ax(ax_b, grid_axis="x")

    sel_order_b = [
        "ig_10",
        "atp_signed",
        "relp_1bwd_no_ah",
        "relp_1bwd_ah",
        "atp_unsigned",
        "prompt_split",
        "unsup_jlens",
        "blind",
    ]
    leaking_set = {"ig_10", "atp_signed", "relp_1bwd_no_ah", "relp_1bwd_ah"}

    # Add a clear visual gap between the 4 leaking selectors (top) and 4 cures (bottom)
    y_positions = np.array([7.5, 6.5, 5.5, 4.5, 3.0, 2.0, 1.0, 0.0], dtype=np.float64)
    bar_h = 0.34

    # Compute exact cure 2*SE noise band from disk (max 2*SE across the 4 cures)
    cure_2se = []
    for sel in ("atp_unsigned", "prompt_split", "unsup_jlens", "blind"):
        for b in ("sae_8x", "sae_32x"):
            c = idx[(llama, 16, "mlp_out", "in_dist_cf", b, sel, 64, "pure_noise_norm_matched")]
            cure_2se.append(2.0 * float(c["odd_z_tilde_gold_se"]))
    noise_band = max(cure_2se)

    ax_b.axvspan(-noise_band, noise_band, color=PALETTE["band_null"], alpha=0.80, zorder=0)
    ax_b.axvline(0.0, color=PALETTE["charcoal"], lw=0.9, zorder=2)
    ax_b.axhline(3.75, color="#9CA3AF", linestyle="--", lw=0.9, zorder=1)

    max_x_b = 0.0
    for y_c, sel in zip(y_positions, sel_order_b):
        is_leak = sel in leaking_set
        col_8x = PALETTE["vermilion"] if is_leak else PALETTE["teal"]
        col_32x = PALETTE["coral"] if is_leak else PALETTE["sky"]

        c8 = idx[(llama, 16, "mlp_out", "in_dist_cf", "sae_8x", sel, 64, "pure_noise_norm_matched")]
        c32 = idx[(llama, 16, "mlp_out", "in_dist_cf", "sae_32x", sel, 64, "pure_noise_norm_matched")]
        v8, se8 = float(c8["odd_z_tilde_gold"]), float(c8["odd_z_tilde_gold_se"])
        v32, se32 = float(c32["odd_z_tilde_gold"]), float(c32["odd_z_tilde_gold_se"])

        ax_b.barh(
            y_c + bar_h / 2,
            v8,
            height=bar_h,
            xerr=se8,
            color=col_8x,
            edgecolor="white",
            linewidth=0.5,
            error_kw=dict(ecolor=PALETTE["charcoal"], elinewidth=0.9, capsize=2.2),
            zorder=3,
        )
        ax_b.barh(
            y_c - bar_h / 2,
            v32,
            height=bar_h,
            xerr=se32,
            color=col_32x,
            edgecolor="white",
            linewidth=0.5,
            error_kw=dict(ecolor=PALETTE["charcoal"], elinewidth=0.9, capsize=2.2),
            zorder=3,
        )

        # Exact z-score annotations
        if is_leak:
            x_lbl8 = v8 + se8 + 0.045
            x_lbl32 = v32 + se32 + 0.045
            ax_b.text(
                x_lbl8,
                y_c + bar_h / 2,
                _fmt_sigma(v8, se8),
                va="center",
                ha="left",
                fontsize=7.5,
                fontweight="bold",
                color=PALETTE["crimson"],
            )
            ax_b.text(
                x_lbl32,
                y_c - bar_h / 2,
                _fmt_sigma(v32, se32),
                va="center",
                ha="left",
                fontsize=7.3,
                color="#9A3412",
            )
            max_x_b = max(max_x_b, x_lbl8 + 0.50, x_lbl32 + 0.50)
        else:
            x_lbl = max(v8 + se8, v32 + se32, noise_band) + 0.055
            z8 = v8 / se8
            z32 = v32 / se32
            ax_b.text(
                x_lbl,
                y_c,
                f"8×: {z8:+.1f}σ  |  32×: {z32:+.1f}σ",
                va="center",
                ha="left",
                fontsize=7.3,
                color="#0F766E",
            )

    # Case-B midpoint RelP overlay markers on the `relp_1bwd_ah` row — placed in open right whitespace
    cb_map = summary.get("case_b_relp_per_pert") or {}
    y_relp_ah = y_positions[sel_order_b.index("relp_1bwd_ah")]
    if "sae_8x" in cb_map and "sae_32x" in cb_map:
        m8 = float(cb_map["sae_8x"]["pure_noise_norm_matched_midpoint"]["summary"]["odd_z_tilde_gold"])
        m32 = float(cb_map["sae_32x"]["pure_noise_norm_matched_midpoint"]["summary"]["odd_z_tilde_gold"])
        ax_b.scatter(
            [m8, m32],
            [y_relp_ah + bar_h / 2, y_relp_ah - bar_h / 2],
            marker="D",
            s=32,
            facecolors="#111827",
            edgecolors="white",
            linewidths=0.7,
            zorder=6,
        )
        d8 = float(cb_map["sae_8x"]["delta_midpoint_minus_1bwd"]["pure_noise_norm_matched_odd_z_tilde_gold"])
        d32 = float(cb_map["sae_32x"]["delta_midpoint_minus_1bwd"]["pure_noise_norm_matched_odd_z_tilde_gold"])
        ax_b.annotate(
            f"Case-B midpoint RelP\n(Δ = {d8:+.3f} / {d32:+.3f})",
            xy=(m32, y_relp_ah - bar_h / 2),
            xytext=(1.86, 4.28),
            fontsize=6.9,
            color=PALETTE["charcoal"],
            ha="left",
            va="center",
            arrowprops=dict(arrowstyle="->", color="#374151", lw=0.85, connectionstyle="arc3,rad=0.18"),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#F59E0B", lw=0.7),
            zorder=7,
        )

    ax_b.set_yticks(y_positions)
    ax_b.set_yticklabels([SELECTOR_LABELS[s] for s in sel_order_b], fontsize=8.4)
    ax_b.set_xlim(-0.24, max(2.85, max_x_b))
    ax_b.set_ylim(-0.88, 8.55)
    ax_b.set_xlabel(r"Pure-Noise Directional Leakage $\mathrm{odd}\;\tilde{z}_{\mathrm{gold}}$ ($\pm$SE)")
    ax_b.set_title("Pure-Noise Leakage (Llama-3.1-8B L16, $k=64$)", pad=10)

    # Group headers cleanly positioned in whitespace above each block
    ax_b.text(
        0.985,
        0.982,
        "Leaking Selectors (13.2σ–16.2σ)",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        fontweight="bold",
        color=PALETTE["crimson"],
    )
    ax_b.text(
        0.985,
        0.470,
        "Zero-Leakage Cures",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        fontweight="bold",
        color="#0F766E",
    )
    ax_b.text(
        0.04,
        -0.78,
        "±2σ null",
        ha="left",
        va="bottom",
        fontsize=6.9,
        color=PALETTE["muted"],
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=6,
    )

    leg_b = [
        mpatches.Patch(facecolor=PALETTE["vermilion"], label="SAE-8× (leak)"),
        mpatches.Patch(facecolor=PALETTE["coral"], label="SAE-32× (leak)"),
        mpatches.Patch(facecolor=PALETTE["teal"], label="SAE-8× (cure)"),
        mpatches.Patch(facecolor=PALETTE["sky"], label="SAE-32× (cure)"),
        mlines.Line2D([], [], color="none", marker="D", ms=5, mfc="#111827", mec="white", label="Midpoint RelP"),
    ]
    ax_b.legend(
        handles=leg_b,
        loc="lower right",
        fontsize=7.0,
        ncol=1,
        borderpad=0.38,
        handlelength=1.1,
        framealpha=0.95,
    )

    # -----------------------------------------------------------------------
    # Panel C: Stacked Raw SVD/SAE Inversion (Top) & adv_Q2 Sign Flip (Bottom)
    # -----------------------------------------------------------------------
    inner_c = gridspec.GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=outer[0, 2],
        height_ratios=[1.02, 1.0],
        hspace=0.14,
    )
    ax_c1 = fig.add_subplot(inner_c[0, 0])
    ax_c2 = fig.add_subplot(inner_c[1, 0], sharex=ax_c1)
    _clean_ax(ax_c1, grid_axis="y")
    _clean_ax(ax_c2, grid_axis="y")

    x_c = np.array([0.0, 1.0, 2.0, 3.0, 4.35, 5.35, 6.35, 7.35], dtype=np.float64)
    w_bar = 0.35

    ratios_8, ratios_32 = [], []
    adv_8, adv_8_se, adv_32, adv_32_se = [], [], [], []
    for sel in sel_order_c:
        c_svd = idx[(llama, 16, "mlp_out", "in_dist_cf", "w_down_svd", sel, 256, "native")]
        for b, r_list, a_list, se_list in (
            ("sae_8x", ratios_8, adv_8, adv_8_se),
            ("sae_32x", ratios_32, adv_32, adv_32_se),
        ):
            c_nat = idx[(llama, 16, "mlp_out", "in_dist_cf", b, sel, 256, "native")]
            c_q2 = idx[(llama, 16, "mlp_out", "in_dist_cf", b, sel, 256, "q2pi_D_norm_matched")]
            r_list.append(float(c_svd["dlp0"]) / float(c_nat["dlp0"]))
            kn = (llama, 16, "mlp_out", "in_dist_cf", b, sel, 256, "native")
            kq = (llama, 16, "mlp_out", "in_dist_cf", b, sel, 256, "q2pi_D_norm_matched")
            md, sed, _ = paired_diff_stats(pi_map.get(kn, []), pi_map.get(kq, []), "dlp0")
            if not math.isfinite(md):
                md = float(c_nat["dlp0"]) - float(c_q2["dlp0"])
                sed = math.hypot(float(c_nat["dlp0_se"]), float(c_q2["dlp0_se"]))
            a_list.append(md)
            se_list.append(sed)

    # Top: Raw SVD / SAE ratio (Zero Norm-Matching!)
    ymax_c1 = max(max(ratios_8), max(ratios_32)) * 1.24
    ax_c1.axhspan(1.0, ymax_c1, color=PALETTE["band_warn"], alpha=0.55, zorder=0)
    ax_c1.axhline(1.0, color=PALETTE["crimson"], linestyle="--", lw=1.05, zorder=2)
    ax_c1.axvline(3.675, color="#9CA3AF", linestyle="--", lw=0.85, zorder=1)

    for i, sel in enumerate(sel_order_c):
        is_leak = sel in leaking_set
        c8_col = PALETTE["vermilion"] if is_leak else PALETTE["teal"]
        c32_col = PALETTE["coral"] if is_leak else PALETTE["sky"]
        ax_c1.bar(x_c[i] - w_bar / 2, ratios_8[i], width=w_bar, color=c8_col, edgecolor="white", lw=0.5, zorder=3)
        ax_c1.bar(x_c[i] + w_bar / 2, ratios_32[i], width=w_bar, color=c32_col, edgecolor="white", lw=0.5, zorder=3)
        top_v = max(ratios_8[i], ratios_32[i])
        ax_c1.text(
            x_c[i],
            top_v + 0.07,
            f"{top_v:.2f}×",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold" if is_leak else "normal",
            color=PALETTE["crimson"] if is_leak else "#0F766E",
        )

    ax_c1.set_ylim(0.0, ymax_c1)
    ax_c1.set_ylabel("Raw SVD / SAE\n(zero rescaling)", fontsize=8.8)
    ax_c1.set_title(r"Raw Unrescaled Inversion & $\mathrm{adv}_{Q_{2\Pi}}$ Flip ($k=256$)", pad=10)
    ax_c1.text(
        -0.42,
        1.07,
        "1.0× (SVD beats SAE)",
        ha="left",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color=PALETTE["crimson"],
    )
    ax_c1.tick_params(axis="x", labelbottom=False)

    # Bottom: adv_Q2 (match) sign flip
    ax_c2.axhline(0.0, color=PALETTE["charcoal"], lw=0.95, zorder=2)
    ax_c2.axvline(3.675, color="#9CA3AF", linestyle="--", lw=0.85, zorder=1)
    for i, sel in enumerate(sel_order_c):
        is_leak = sel in leaking_set
        c8_col = PALETTE["vermilion"] if is_leak else PALETTE["teal"]
        c32_col = PALETTE["coral"] if is_leak else PALETTE["sky"]
        ax_c2.bar(
            x_c[i] - w_bar / 2,
            adv_8[i],
            width=w_bar,
            yerr=adv_8_se[i],
            color=c8_col,
            edgecolor="white",
            lw=0.5,
            error_kw=dict(ecolor=PALETTE["charcoal"], elinewidth=0.8, capsize=1.8),
            zorder=3,
        )
        ax_c2.bar(
            x_c[i] + w_bar / 2,
            adv_32[i],
            width=w_bar,
            yerr=adv_32_se[i],
            color=c32_col,
            edgecolor="white",
            lw=0.5,
            error_kw=dict(ecolor=PALETTE["charcoal"], elinewidth=0.8, capsize=1.8),
            zorder=3,
        )

    ymin_c2 = min(min(adv_8[i] - adv_8_se[i] for i in range(8)), min(adv_32[i] - adv_32_se[i] for i in range(8))) - 0.25
    ymax_c2 = max(max(adv_8[i] + adv_8_se[i] for i in range(8)), max(adv_32[i] + adv_32_se[i] for i in range(8))) + 0.25
    ax_c2.set_ylim(ymin_c2, ymax_c2)
    ax_c2.set_ylabel(r"$\mathrm{adv}_{Q_{2\Pi}}$ (match)" + "\n" + r"(Nat $-$ $Q_{2\Pi}$ $\Delta\ell_0$)", fontsize=8.6)
    ax_c2.set_xticks(x_c)
    ax_c2.set_xticklabels([SELECTOR_SHORT[s] for s in sel_order_c], fontsize=7.6)
    ax_c2.set_xlim(-0.55, 7.90)

    # Subtle group annotations inside C2
    ax_c2.text(
        1.5,
        ymin_c2 + 0.14,
        "Cures: SAE > SVD & adv > 0",
        ha="center",
        va="bottom",
        fontsize=7.3,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.6),
    )
    ax_c2.text(
        5.85,
        ymax_c2 - 0.08,
        "Leaking: sign flips < 0",
        ha="center",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.6),
    )

    _place_aligned_badges(
        fig,
        [
            (ax_a, "A", -0.042),
            (ax_b, "B", -0.056),
            (ax_c1, "C", -0.044),
        ],
        y_offset=0.042,
    )

    out_path = out_dir / "fig1_theorem1_bessel_and_leakage.png"
    return _save_fig(fig, out_path, dpi=dpi, emit_pdf=emit_pdf)


# ===========================================================================
# 4. Figure 2: C8 Rademacher Dissection & Gemma-2-9B 131k Two-Site Basis Law
# ===========================================================================


def render_figure2(
    stage0_dir: Path,
    out_dir: Path,
    *,
    dpi: int = 300,
    emit_pdf: bool = False,
) -> list[Path]:
    summary = load_summary(stage0_dir)
    cells = summary["cells"]
    idx = index_cells(summary)
    llama = _find_model(cells, "llama")
    gemma = _find_model(cells, "gemma")

    # Pre-fetch per_item rows needed for exact paired SEs & p-values in Panels B & C
    needed_keys: set[tuple[Any, ...]] = set()
    for k in (16, 64, 256):
        for b in ("geglu_mlp_exact_prenorm", "geglu_mlp_postnorm_lin", "sae_131k", "w_down_svd"):
            needed_keys.add((gemma, 10, "mlp_out", "in_dist_cf", b, "blind", k, "native"))
            needed_keys.add((gemma, 10, "mlp_out", "in_dist_cf", b, "blind", k, "q_resid_d_norm_matched"))
        for b in ("sae_131k", "resid_pca_svd"):
            needed_keys.add((gemma, 10, "resid_post", "in_dist_cf", b, "blind", k, "native"))
            needed_keys.add((gemma, 10, "resid_post", "in_dist_cf", b, "blind", k, "q_resid_d_norm_matched"))
    for sel in ("blind", "atp_signed"):
        for b in ("geglu_mlp_exact_prenorm", "sae_131k", "w_down_svd"):
            needed_keys.add((gemma, 10, "mlp_out", "in_dist_cf", b, sel, 256, "native"))
            needed_keys.add((gemma, 10, "mlp_out", "in_dist_cf", b, sel, 256, "q2pi_D_norm_matched"))
    pi_map = load_per_item_subset(stage0_dir, needed_keys)

    fig = plt.figure(figsize=(18.8, 5.70))
    outer = gridspec.GridSpec(
        1,
        3,
        figure=fig,
        width_ratios=[1.18, 1.62, 1.08],
        wspace=0.28,
    )

    # -----------------------------------------------------------------------
    # Panel A: C8 Paired Rademacher Dissection on resid_post pure_noise (k=64)
    # -----------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0, 0])
    _clean_ax(ax_a, grid_axis="y")

    groups_a = [
        (llama, 16, "sae_8x", "blind", "Llama L16\nBlind |Δc|"),
        (gemma, 10, "sae_131k", "blind", "Gemma-2 L10\nBlind |Δc|"),
        (llama, 16, "sae_8x", "atp_signed", "Llama L16\nAtP (signed)"),
        (gemma, 10, "sae_131k", "atp_signed", "Gemma-2 L10\nAtP (signed)"),
    ]
    x_a = np.array([0.0, 1.24, 2.66, 3.90], dtype=np.float64)
    bw = 0.27

    ax_a.axhline(0.0, color=PALETTE["charcoal"], lw=0.95, zorder=2)
    ax_a.axvline(1.95, color="#9CA3AF", linestyle="--", lw=0.9, zorder=1)
    ax_a.axvspan(-0.56, 1.95, color=PALETTE["band_safe"], alpha=0.22, zorder=0)
    ax_a.axvspan(1.95, 4.46, color=PALETTE["band_warn"], alpha=0.22, zorder=0)

    for i, (mdl, lyr, b, sel, _) in enumerate(groups_a):
        c = idx[(mdl, lyr, "resid_post", "in_dist_cf", b, sel, 64, "pure_noise_norm_matched")]
        v_dlp, se_dlp = float(c["dlp0"]), float(c["dlp0_se"])
        v_even, se_even = float(c["even_lp0"]), float(c["even_lp0_se"])
        v_odd, se_odd = float(c["odd_z_tilde_gold"]), float(c["odd_z_tilde_gold_se"])

        ax_a.bar(
            x_a[i] - bw,
            v_dlp,
            width=bw * 0.94,
            yerr=se_dlp,
            color=PALETTE["blue"],
            edgecolor="white",
            lw=0.5,
            error_kw=dict(ecolor=PALETTE["charcoal"], elinewidth=0.85, capsize=2.0),
            zorder=3,
            label=(r"Matched $\Delta\ell_0$" if i == 0 else None),
        )
        ax_a.bar(
            x_a[i],
            v_even,
            width=bw * 0.94,
            yerr=se_even,
            color=PALETTE["amber"],
            edgecolor="white",
            lw=0.5,
            error_kw=dict(ecolor=PALETTE["charcoal"], elinewidth=0.85, capsize=2.0),
            zorder=3,
            label=(r"$\mathrm{even}_{\ell_0}$ (corrupt disruption)" if i == 0 else None),
        )
        ax_a.bar(
            x_a[i] + bw,
            v_odd,
            width=bw * 0.94,
            yerr=se_odd,
            color=PALETTE["vermilion"],
            edgecolor="white",
            lw=0.5,
            error_kw=dict(ecolor=PALETTE["charcoal"], elinewidth=0.85, capsize=2.0),
            zorder=3,
            label=(r"$\mathrm{odd}\;\tilde{z}_{\mathrm{gold}}$ (directional)" if i == 0 else None),
        )

        # Annotate exact odd_z_tilde_gold value & sigma with clean non-overlapping placement
        z_odd = v_odd / se_odd
        if sel == "blind":
            if v_odd < 0:
                ax_a.text(
                    x_a[i] + bw + 0.03,
                    v_odd - se_odd - 0.14,
                    f"{v_odd:+.2f}\n({z_odd:+.1f}σ)",
                    ha="center",
                    va="top",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#0F766E",
                )
            else:
                ax_a.text(
                    x_a[i] + bw + 0.14,
                    v_odd + se_odd + 0.14,
                    f"{v_odd:+.2f}\n({z_odd:+.1f}σ)",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#0F766E",
                )
            # Stagger dlp0 & even_lp0 cleanly above bars
            ax_a.text(
                x_a[i] - bw - 0.04,
                v_dlp + se_dlp + 0.12,
                f"{v_dlp:+.2f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color=PALETTE["blue"],
            )
            ax_a.text(
                x_a[i] + 0.02,
                v_even + se_even + 0.36 if i == 0 else v_even + se_even + 0.12,
                f"{v_even:+.2f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                color="#B45309",
            )
        else:
            ax_a.text(
                x_a[i] + bw,
                v_odd + se_odd + 0.16,
                f"{v_odd:+.2f}\n({z_odd:+.1f}σ)",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=PALETTE["crimson"],
            )

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([g[4] for g in groups_a], fontsize=8.0)
    ax_a.set_xlim(-0.56, 4.46)
    ax_a.set_ylim(-1.65, 6.75)
    ax_a.set_ylabel(r"Pure-Noise Effect on $\mathrm{resid\_post}$ ($\pm$SE)")
    ax_a.set_title(r"C8 Rademacher Dissection ($\mathrm{resid\_post}$, $k=64$)", pad=10)

    # Clear explanatory headers inside shaded zones
    ax_a.text(
        0.66,
        2.55,
        "Blind: even disruption only\n" + r"($|z_{\mathrm{odd}}| \leq 1.0$, zero leakage)",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#86EFAC", lw=0.75, alpha=0.94),
    )
    ax_a.text(
        3.22,
        6.45,
        "AtP: true directional leakage",
        ha="center",
        va="top",
        fontsize=7.6,
        fontweight="bold",
        color=PALETTE["crimson"],
    )
    ax_a.legend(loc="upper left", fontsize=7.3, borderpad=0.38, framealpha=0.95)

    # -----------------------------------------------------------------------
    # Panel B: Two-Site Basis Law at 131k Width (Gemma-2-9B L10, Blind |Δc|)
    # -----------------------------------------------------------------------
    inner_b = gridspec.GridSpecFromSubplotSpec(
        1,
        2,
        subplot_spec=outer[0, 1],
        width_ratios=[1.05, 0.98],
        wspace=0.40,
    )
    ax_b1 = fig.add_subplot(inner_b[0, 0])
    ax_b2 = fig.add_subplot(inner_b[0, 1])
    _clean_ax(ax_b1, grid_axis="y")
    _clean_ax(ax_b2, grid_axis="y")

    ks = [16, 64, 256]
    xk = np.array([0.0, 1.0, 2.0])

    # B1: mlp_out (GeGLU exact & postnorm_lin beat 131k SAE & W_down SVD)
    b1_specs = [
        ("geglu_mlp_exact_prenorm", "GeGLU (exact prenorm)", PALETTE["teal"], "o", "-", 2.2),
        ("geglu_mlp_postnorm_lin", "GeGLU (postnorm lin.)", PALETTE["sky"], "s", "--", 1.9),
        ("sae_131k", "SAE-131k (32×)", PALETTE["blue"], "D", "-", 2.1),
        ("w_down_svd", r"$W_{\mathrm{down}}$ SVD (4k)", PALETTE["slate"], "^", ":", 1.8),
    ]
    for b, lbl, col, mk, ls, lw in b1_specs:
        ys = [float(idx[(gemma, 10, "mlp_out", "in_dist_cf", b, "blind", k, "native")]["dlp0"]) for k in ks]
        ses = [float(idx[(gemma, 10, "mlp_out", "in_dist_cf", b, "blind", k, "native")]["dlp0_se"]) for k in ks]
        ax_b1.errorbar(
            xk,
            ys,
            yerr=ses,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=5.8,
            markeredgecolor="white",
            markeredgewidth=0.5,
            capsize=2.6,
            elinewidth=1.0,
            label=lbl,
            zorder=4,
        )

    # Exact paired p-value at k=256 (GeGLU exact vs 131k SAE)
    k_geglu_256 = (gemma, 10, "mlp_out", "in_dist_cf", "geglu_mlp_exact_prenorm", "blind", 256, "native")
    k_sae_256 = (gemma, 10, "mlp_out", "in_dist_cf", "sae_131k", "blind", 256, "native")
    _, _, p_geglu_vs_sae = paired_diff_stats(pi_map[k_geglu_256], pi_map[k_sae_256], "dlp0")
    y_geglu_256 = float(idx[k_geglu_256]["dlp0"])
    y_sae_256 = float(idx[k_sae_256]["dlp0"])

    # Clean vertical bracket at x = 2.10 between GeGLU exact and SAE-131k
    bx = 2.10
    ax_b1.plot([bx - 0.05, bx, bx, bx - 0.05], [y_sae_256, y_sae_256, y_geglu_256, y_geglu_256], color=PALETTE["teal"], lw=1.15)
    ax_b1.text(
        bx + 0.05,
        0.5 * (y_geglu_256 + y_sae_256),
        f"GeGLU >\n131k SAE\n({_fmt_p(p_geglu_vs_sae)})",
        va="center",
        ha="left",
        fontsize=6.9,
        fontweight="bold",
        color="#0F766E",
    )

    ax_b1.set_xticks(xk)
    ax_b1.set_xticklabels([str(k) for k in ks])
    ax_b1.set_xlim(-0.22, 2.88)
    ax_b1.set_ylim(-0.02, 0.56)
    ax_b1.set_xlabel(r"Sparse Budget $k$ (Blind $|\Delta c|$)")
    ax_b1.set_ylabel(r"Native Restoration $\Delta\ell_0$ ($\pm$SE)")
    ax_b1.set_title(r"Gemma-2 L10 $\mathrm{mlp\_out}$ (Native > 131k)", fontsize=9.4, pad=10)
    ax_b1.legend(loc="upper left", fontsize=7.0, borderpad=0.35, framealpha=0.94)

    # B2: resid_post (131k SAE crushes resid_pca_svd on adv_Qr)
    b2_specs = [
        ("sae_131k", "SAE-131k (32×)", PALETTE["blue"], "D", "-", 2.2),
        ("resid_pca_svd", "Resid PCA/SVD (4k)", PALETTE["slate"], "^", "--", 2.0),
    ]
    b2_vals: dict[str, list[float]] = {}
    for b, lbl, col, mk, ls, lw in b2_specs:
        ys, ses = [], []
        for k in ks:
            kn = (gemma, 10, "resid_post", "in_dist_cf", b, "blind", k, "native")
            kq = (gemma, 10, "resid_post", "in_dist_cf", b, "blind", k, "q_resid_d_norm_matched")
            md, sed, _ = paired_diff_stats(pi_map[kn], pi_map[kq], "dlp0")
            ys.append(md)
            ses.append(sed)
        b2_vals[b] = ys
        ax_b2.errorbar(
            xk,
            ys,
            yerr=ses,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=6.0,
            markeredgecolor="white",
            markeredgewidth=0.5,
            capsize=2.6,
            elinewidth=1.0,
            label=lbl,
            zorder=4,
        )

    # Paired p-value for SAE-131k vs resid_pca_svd on adv_Qr at k=256
    r_sae_n = pi_map[(gemma, 10, "resid_post", "in_dist_cf", "sae_131k", "blind", 256, "native")]
    r_sae_q = pi_map[(gemma, 10, "resid_post", "in_dist_cf", "sae_131k", "blind", 256, "q_resid_d_norm_matched")]
    r_pca_n = pi_map[(gemma, 10, "resid_post", "in_dist_cf", "resid_pca_svd", "blind", 256, "native")]
    r_pca_q = pi_map[(gemma, 10, "resid_post", "in_dist_cf", "resid_pca_svd", "blind", 256, "q_resid_d_norm_matched")]
    adv_sae_arr = np.asarray([a["dlp0"] - b_["dlp0"] for a, b_ in zip(r_sae_n, r_sae_q)], dtype=np.float64)
    adv_pca_arr = np.asarray([a["dlp0"] - b_["dlp0"] for a, b_ in zip(r_pca_n, r_pca_q)], dtype=np.float64)
    _, p_resid_256 = stats.ttest_rel(adv_sae_arr, adv_pca_arr)

    y_sae_r = b2_vals["sae_131k"][-1]
    y_pca_r = b2_vals["resid_pca_svd"][-1]
    ax_b2.text(
        2.0,
        y_sae_r + 0.72,
        f"+{y_sae_r:.2f}",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color=PALETTE["blue"],
    )
    ax_b2.text(
        2.0,
        y_pca_r - 0.36,
        f"+{y_pca_r:.2f}",
        ha="center",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color=PALETTE["slate"],
    )
    ax_b2.annotate(
        "",
        xy=(2.18, y_sae_r - 0.15),
        xytext=(2.18, y_pca_r + 0.15),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["blue"], lw=1.25),
    )
    ax_b2.text(
        2.26,
        0.5 * (y_sae_r + y_pca_r),
        f"{y_sae_r / y_pca_r:.1f}×\n({_fmt_p(float(p_resid_256))})",
        ha="left",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=PALETTE["blue"],
    )

    ax_b2.set_xticks(xk)
    ax_b2.set_xticklabels([str(k) for k in ks])
    ax_b2.set_xlim(-0.22, 2.94)
    ax_b2.set_ylim(-0.35, 10.15)
    ax_b2.set_xlabel(r"Sparse Budget $k$ (Blind $|\Delta c|$)")
    ax_b2.set_ylabel(r"De-Confounded $\mathrm{adv}_{Q_{\mathrm{resid}}}$ ($\pm$SE)")
    ax_b2.set_title(r"Gemma-2 L10 $\mathrm{resid\_post}$ (131k $\gg$ PCA)", fontsize=9.4, pad=10)
    ax_b2.legend(loc="lower left", fontsize=7.1, borderpad=0.35, framealpha=0.94)

    # -----------------------------------------------------------------------
    # Panel C: AtP Destroys the Two-Site Law on Gemma-2-9B L10 131k (k=256)
    # -----------------------------------------------------------------------
    inner_c = gridspec.GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=outer[0, 2],
        height_ratios=[1.12, 1.0],
        hspace=0.28,
    )
    ax_c1 = fig.add_subplot(inner_c[0, 0])
    ax_c2 = fig.add_subplot(inner_c[1, 0])
    _clean_ax(ax_c1, grid_axis="y")
    _clean_ax(ax_c2, grid_axis="y")

    # Top C1: Raw Native Δlp0 under Blind vs AtP (SVD/SAE = 0.54x -> 1.67x)
    c1_bases = [
        ("geglu_mlp_exact_prenorm", "GeGLU (exact)", PALETTE["teal"]),
        ("sae_131k", "SAE-131k", PALETTE["blue"]),
        ("w_down_svd", r"$W_{\mathrm{down}}$ SVD", PALETTE["slate"]),
    ]
    x_sel = np.array([0.0, 1.25], dtype=np.float64)
    w_c1 = 0.25
    ax_c1.axvline(0.625, color="#9CA3AF", linestyle="--", lw=0.85, zorder=1)

    for s_idx, sel in enumerate(("blind", "atp_signed")):
        vals_s = {}
        for b_idx, (b, lbl, col) in enumerate(c1_bases):
            c = idx[(gemma, 10, "mlp_out", "in_dist_cf", b, sel, 256, "native")]
            v, se = float(c["dlp0"]), float(c["dlp0_se"])
            vals_s[b] = (v, se)
            xpos = x_sel[s_idx] + (b_idx - 1) * w_c1
            ax_c1.bar(
                xpos,
                v,
                width=w_c1 * 0.92,
                yerr=se,
                color=col,
                edgecolor="white",
                lw=0.5,
                error_kw=dict(ecolor=PALETTE["charcoal"], elinewidth=0.8, capsize=1.9),
                label=(lbl if s_idx == 0 else None),
                zorder=3,
            )
            ax_c1.text(
                xpos,
                v + se + 0.06,
                f"{v:+.2f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold" if (sel == "atp_signed" and b == "w_down_svd") else "normal",
                color=PALETTE["crimson"] if (sel == "atp_signed" and b == "w_down_svd") else PALETTE["charcoal"],
            )
        ratio = vals_s["w_down_svd"][0] / vals_s["sae_131k"][0]
        if sel == "blind":
            ax_c1.text(
                x_sel[s_idx],
                1.25,
                f"SVD / SAE = {ratio:.2f}×\n(correct order)",
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color="#0F766E",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDF4", edgecolor="#86EFAC", lw=0.7),
            )
        else:
            ax_c1.text(
                x_sel[s_idx],
                3.02,
                f"SVD / SAE = {ratio:.2f}× (INVERTED!)",
                ha="center",
                va="top",
                fontsize=7.2,
                fontweight="bold",
                color=PALETTE["crimson"],
                bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.7),
            )

    ax_c1.set_xticks(x_sel)
    ax_c1.set_xticklabels(["Blind |Δc|", "AtP (signed)"], fontsize=8.3)
    ax_c1.set_xlim(-0.52, 1.77)
    ax_c1.set_ylim(0.0, 3.16)
    ax_c1.set_ylabel(r"Raw $\Delta\ell_0$ ($\pm$SE)", fontsize=8.6)
    ax_c1.set_title("AtP Destroys Gemma-2-9B 131k Law ($k=256$)", pad=10)
    ax_c1.legend(loc="upper left", fontsize=6.9, borderpad=0.30, handlelength=1.1, framealpha=0.94)

    # Bottom C2: SAE-131k adv_Q2 & odd_adv_Q2 (Blind vs AtP)
    ax_c2.axhline(0.0, color=PALETTE["charcoal"], lw=0.95, zorder=2)
    ax_c2.axvline(0.625, color="#9CA3AF", linestyle="--", lw=0.85, zorder=1)

    w_c2 = 0.28
    for s_idx, sel in enumerate(("blind", "atp_signed")):
        kn = (gemma, 10, "mlp_out", "in_dist_cf", "sae_131k", sel, 256, "native")
        kq = (gemma, 10, "mlp_out", "in_dist_cf", "sae_131k", sel, 256, "q2pi_D_norm_matched")
        adv_dlp, se_dlp, _ = paired_diff_stats(pi_map[kn], pi_map[kq], "dlp0")
        adv_odd, se_odd, _ = paired_diff_stats(pi_map[kn], pi_map[kq], "odd_z_tilde_gold")

        col1 = PALETTE["teal"] if sel == "blind" else PALETTE["vermilion"]
        col2 = PALETTE["sky"] if sel == "blind" else PALETTE["coral"]
        ax_c2.bar(
            x_sel[s_idx] - w_c2 / 2,
            adv_dlp,
            width=w_c2 * 0.92,
            yerr=se_dlp,
            color=col1,
            edgecolor="white",
            lw=0.5,
            error_kw=dict(ecolor=PALETTE["charcoal"], elinewidth=0.85, capsize=2.0),
            zorder=3,
        )
        ax_c2.bar(
            x_sel[s_idx] + w_c2 / 2,
            adv_odd,
            width=w_c2 * 0.92,
            yerr=se_odd,
            color=col2,
            edgecolor="white",
            lw=0.5,
            error_kw=dict(ecolor=PALETTE["charcoal"], elinewidth=0.85, capsize=2.0),
            zorder=3,
        )
        for dx_off, val, se in (
            (-w_c2 / 2, adv_dlp, se_dlp),
            (+w_c2 / 2, adv_odd, se_odd),
        ):
            y_pos = (val + se + 0.08) if val >= 0 else (val - se - 0.10)
            va = "bottom" if val >= 0 else "top"
            ax_c2.text(
                x_sel[s_idx] + dx_off,
                y_pos,
                f"{val:+.2f}",
                ha="center",
                va=va,
                fontsize=7.3,
                fontweight="bold",
                color="#0F766E" if sel == "blind" else PALETTE["crimson"],
            )

    ax_c2.set_xticks(x_sel)
    ax_c2.set_xticklabels(["Blind |Δc|\n(SAE-131k)", "AtP (signed)\n(SAE-131k)"], fontsize=8.1)
    ax_c2.set_xlim(-0.52, 1.77)
    ax_c2.set_ylim(-2.38, 0.72)
    ax_c2.set_ylabel(r"SAE-131k $\mathrm{adv}_{Q_{2\Pi}}$ ($\pm$SE)", fontsize=8.4)

    leg_c2 = [
        mpatches.Patch(facecolor=PALETTE["teal"], label=r"$\mathrm{adv}_{Q_{2\Pi}}$ (Blind)"),
        mpatches.Patch(facecolor=PALETTE["sky"], label=r"$\mathrm{odd\;adv}_{Q_{2\Pi}}$ (Blind)"),
        mpatches.Patch(facecolor=PALETTE["vermilion"], label=r"$\mathrm{adv}_{Q_{2\Pi}}$ (AtP)"),
        mpatches.Patch(facecolor=PALETTE["coral"], label=r"$\mathrm{odd\;adv}_{Q_{2\Pi}}$ (AtP)"),
    ]
    ax_c2.legend(
        handles=leg_c2,
        loc="lower left",
        fontsize=6.8,
        ncol=1,
        borderpad=0.32,
        handlelength=1.05,
        framealpha=0.95,
    )

    _place_aligned_badges(
        fig,
        [
            (ax_a, "A", -0.042),
            (ax_b1, "B", -0.042),
            (ax_c1, "C", -0.042),
        ],
        y_offset=0.042,
    )

    out_path = out_dir / "fig2_c8_rademacher_and_gemma131k_twosite.png"
    return _save_fig(fig, out_path, dpi=dpi, emit_pdf=emit_pdf)


# ===========================================================================
# 5. Figure 3 (Auto-Rendered): Transcoders, 3 Architectural Paradigms & MoE
# ===========================================================================


def _pick_target_k(cells: Sequence[Mapping[str, Any]], preferred: int = 64) -> int:
    ks = sorted({int(c["k"]) for c in cells if "k" in c})
    if not ks:
        return preferred
    if preferred in ks:
        return preferred
    return min(ks, key=lambda x: abs(x - preferred))


def render_figure3(
    stage1a_dir: Path,
    stage2_dir: Path,
    out_dir: Path,
    *,
    stage0_dir: Path | None = None,
    dpi: int = 300,
    emit_pdf: bool = False,
) -> list[Path] | None:
    s1a_path = stage1a_dir / "summary.json"
    s2_path = stage2_dir / "summary.json"
    if not s1a_path.is_file() and not s2_path.is_file():
        print(
            f"[skip] Figure 3: neither {s1a_path} nor {s2_path} exists yet.",
            flush=True,
        )
        return None

    s1a = load_summary(stage1a_dir) if s1a_path.is_file() else None
    s1a_fp32_p = stage1a_dir / "fp32_anchor" / "summary.json"
    s1a_fp32 = load_summary(stage1a_dir / "fp32_anchor") if s1a_fp32_p.is_file() else None
    s0 = load_summary(stage0_dir) if (stage0_dir is not None and (stage0_dir / "summary.json").is_file()) else None
    s2 = load_summary(stage2_dir) if s2_path.is_file() else None

    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.5), gridspec_kw={"wspace": 0.30})
    ax_a, ax_b, ax_c = axes

    # Helper to draw a grouped selector-comparison bar chart for one paradigm
    def _plot_paradigm_panel(
        ax: plt.Axes,
        summary_obj: Mapping[str, Any] | None,
        *,
        model_substr: str,
        preferred_bases: Sequence[str],
        title: str,
        site: str = "mlp_out",
        regime: str | None = None,
        fallback_summary: Mapping[str, Any] | None = None,
    ) -> None:
        _clean_ax(ax, grid_axis="y")
        ax.set_title(title, pad=10)
        if summary_obj is None:
            ax.text(
                0.5,
                0.5,
                "Awaiting results\n(auto-renders when summary.json lands)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9.5,
                color=PALETTE["muted"],
            )
            return

        # Combine main cells + optional fallback (e.g. Stage-0 L16 sae_8x/swiglu_mlp alongside Stage-1A L16 transcoders)
        all_cells = list(summary_obj.get("cells") or [])
        if fallback_summary is not None:
            existing_keys = {
                (str(c["model"]), int(c["layer"]), str(c["site"]), str(c["regime"]), str(c["basis"]), str(c["selector"]), int(c["k"]), str(c["variant"]))
                for c in all_cells
            }
            for c in fallback_summary.get("cells") or []:
                ck = (str(c["model"]), int(c["layer"]), str(c["site"]), str(c["regime"]), str(c["basis"]), str(c["selector"]), int(c["k"]), str(c["variant"]))
                if ck not in existing_keys:
                    all_cells.append(c)

        cells = [
            c
            for c in all_cells
            if model_substr.lower() in str(c.get("model", "")).lower()
            and str(c.get("site", "")) == site
            and (regime is None or str(c.get("regime", "")) == regime)
        ]
        if not cells:
            ax.text(0.5, 0.5, f"No {model_substr} cells found", transform=ax.transAxes, ha="center", va="center")
            return

        # Pick primary layer present
        layers = sorted({int(c["layer"]) for c in cells})
        target_layer = layers[-1]
        if 16 in layers and "llama" in model_substr.lower():
            target_layer = 16
        elif 6 in layers and "gemma" in model_substr.lower():
            target_layer = 6
        elif 30 in layers and "qwen" in model_substr.lower():
            target_layer = 30
        l_cells = [c for c in cells if int(c["layer"]) == target_layer]
        target_k = _pick_target_k(l_cells, preferred=64)
        idx_l = index_cells({"cells": l_cells})
        reg_use = regime or str(l_cells[0]["regime"])
        model_use = str(l_cells[0]["model"])

        avail_bases = [b for b in preferred_bases if any(c["basis"] == b for c in l_cells)]
        sel_plot = [
            s
            for s in ("blind", "unsup_jlens", "prompt_split", "relp_1bwd_ah", "atp_signed", "ig_10")
            if any(c["selector"] == s for c in l_cells)
        ]
        if not avail_bases or not sel_plot:
            ax.text(0.5, 0.5, "Insufficient basis/selector cells", transform=ax.transAxes, ha="center", va="center")
            return

        x = np.arange(len(sel_plot), dtype=np.float64)
        w = min(0.76 / max(len(avail_bases), 1), 0.22)
        basis_color_map = {
            "transcoder_8x": PALETTE["indigo"],
            "transcoder_32x": PALETTE["blue"],
            "transcoder_16k": PALETTE["indigo"],
            "sae_8x": PALETTE["teal"],
            "sae_16k": PALETTE["blue"],
            "moe_sae_1M": PALETTE["indigo"],
            "swiglu_mlp": PALETTE["amber"],
            "geglu_mlp_exact_prenorm": PALETTE["teal"],
            "geglu_mlp_postnorm_lin": PALETTE["amber"],
            "moe_native_neurons": PALETTE["blue"],
            "w_down_svd": PALETTE["slate"],
        }
        b_palette = [PALETTE["indigo"], PALETTE["blue"], PALETTE["teal"], PALETTE["amber"], PALETTE["slate"]]

        ax.axhline(0.0, color=PALETTE["charcoal"], lw=0.9, zorder=2)
        y_max_seen = 0.2
        y_min_seen = -0.1
        for bi, b in enumerate(avail_bases):
            vals, ses = [], []
            for sel in sel_plot:
                c = idx_l.get((model_use, target_layer, site, reg_use, b, sel, target_k, "pure_noise_norm_matched"))
                v = float(c["odd_z_tilde_gold"]) if c and _is_finite(c.get("odd_z_tilde_gold")) else 0.0
                se = float(c["odd_z_tilde_gold_se"]) if c and _is_finite(c.get("odd_z_tilde_gold_se")) else 0.0
                vals.append(v)
                ses.append(se)
                y_max_seen = max(y_max_seen, v + se)
                y_min_seen = min(y_min_seen, v - se)
            offset = (bi - 0.5 * (len(avail_bases) - 1)) * w
            ax.bar(
                x + offset,
                vals,
                width=w * 0.92,
                yerr=ses,
                color=basis_color_map.get(b, b_palette[bi % len(b_palette)]),
                edgecolor="white",
                lw=0.45,
                error_kw=dict(ecolor=PALETTE["charcoal"], elinewidth=0.75, capsize=1.8),
                label=BASIS_LABELS.get(b, b),
                zorder=3,
            )

        ax.set_ylim(min(y_min_seen * 1.25, -0.22), max(y_max_seen * 1.24, 0.45))
        ax.set_xticks(x)
        ax.set_xticklabels([SELECTOR_SHORT.get(s, s) for s in sel_plot], fontsize=8.0)
        ax.set_ylabel(rf"Pure-Noise $\mathrm{{odd}}\;\tilde{{z}}_{{\mathrm{{gold}}}}$ (L{target_layer}, $k={target_k}$)")
        ax.legend(loc="upper left", fontsize=7.0, borderpad=0.32, framealpha=0.95)

        # Annotate layer-specific Theorem 1* R² (merging fallback entries when panel merges summaries)
        t1_entries: list[Mapping[str, Any]] = []
        seen_t1: set[tuple[Any, ...]] = set()
        for src_sum in (summary_obj, fallback_summary):
            if src_sum is None:
                continue
            for ent in (src_sum.get("theorem1_star") or {}).get("entries") or []:
                if (
                    str(ent.get("model", "")) == model_use
                    and int(ent.get("layer", -1)) == target_layer
                    and str(ent.get("site", "")) == site
                    and (regime is None or str(ent.get("regime", "")) == reg_use)
                ):
                    ek = (str(ent["basis"]), str(ent["selector"]), int(ent["k"]), str(ent.get("regime", "")))
                    if ek not in seen_t1:
                        seen_t1.add(ek)
                        t1_entries.append(ent)
        panel_r2: float | None = None
        if len(t1_entries) >= 3:
            yt = np.array([float(e["emp_cos_pure_noise"]) for e in t1_entries], dtype=np.float64)
            yp = np.array([float(e["pred_cos"]) for e in t1_entries], dtype=np.float64)
            ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
            if ss_tot > 1e-12:
                panel_r2 = float(1.0 - np.sum((yt - yp) ** 2) / ss_tot)
        if panel_r2 is None:
            t1_pn = (summary_obj.get("theorem1_star") or {}).get("pure_noise_lp0_fit") or {}
            if _is_finite(t1_pn.get("r2")):
                panel_r2 = float(t1_pn["r2"])
        if panel_r2 is not None and _is_finite(panel_r2):
            ax.text(
                0.97,
                0.965,
                f"L{target_layer} Theorem 1* $R^2 = {panel_r2:.3f}$",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.6,
                fontweight="bold",
                color=PALETTE["charcoal"],
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
                zorder=6,
            )

    # Panel A: Dense SwiGLU + LXTC Transcoders (Llama-3.1-8B) + fp32 parity inset
    _plot_paradigm_panel(
        ax_a,
        s1a,
        model_substr="llama",
        preferred_bases=("transcoder_8x", "transcoder_32x", "sae_8x", "swiglu_mlp", "w_down_svd"),
        title="Dense SwiGLU + LXTC Transcoders (Llama-3.1-8B)",
        regime="in_dist_cf",
        fallback_summary=s0,
    )

    if s1a_fp32 is not None and (s1a is not None or s0 is not None):
        # Match bf16 cells from Stage-1A or Stage-0 against fp32_anchor (L16 sae_8x & swiglu_mlp)
        idx_bf: dict[tuple[Any, ...], Mapping[str, Any]] = {}
        if s0 is not None:
            idx_bf.update(index_cells(s0))
        if s1a is not None:
            idx_bf.update(index_cells(s1a))
        idx_fp = index_cells(s1a_fp32)
        bf_vals, fp_vals = [], []
        for k_fp, c_fp in idx_fp.items():
            if k_fp[-1] != "pure_noise_norm_matched":
                continue
            c_bf = idx_bf.get(k_fp)
            if c_bf and _is_finite(c_bf.get("odd_z_tilde_gold")) and _is_finite(c_fp.get("odd_z_tilde_gold")):
                bf_vals.append(float(c_bf["odd_z_tilde_gold"]))
                fp_vals.append(float(c_fp["odd_z_tilde_gold"]))
        if len(bf_vals) >= 3:
            ins = ax_a.inset_axes([0.11, 0.25, 0.34, 0.34])
            _clean_ax(ins, grid_axis="both")
            lim_lo = min(min(bf_vals), min(fp_vals)) - 0.15
            lim_hi = max(max(bf_vals), max(fp_vals)) + 0.15
            ins.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "--", color="#6B7280", lw=0.9)
            ins.scatter(bf_vals, fp_vals, s=18, color=PALETTE["vermilion"], edgecolors="white", lw=0.35, zorder=4)
            r_fp = float(np.corrcoef(bf_vals, fp_vals)[0, 1])
            ins.set_title(f"bf16 vs fp32 (r={r_fp:.4f})", fontsize=6.7, pad=2.5)
            ins.set_xlabel("bf16", fontsize=6.2, labelpad=1)
            ins.set_ylabel("fp32", fontsize=6.2, labelpad=1)
            ins.tick_params(labelsize=6.0)

    # Panel B: Dense GeGLU + Gemma-Scope Transcoders (Gemma-2-2B)
    _plot_paradigm_panel(
        ax_b,
        s1a,
        model_substr="gemma",
        preferred_bases=("transcoder_16k", "sae_16k", "geglu_mlp_exact_prenorm", "geglu_mlp_postnorm_lin", "w_down_svd"),
        title="Dense GeGLU + Transcoders (Gemma-2-2B)",
        regime="in_dist_cf",
    )

    # Panel C: 128E Sparse MoE (Qwen3-30B-A3B 1.05M SAE vs Native MoE Neurons)
    _plot_paradigm_panel(
        ax_c,
        s2,
        model_substr="qwen",
        preferred_bases=("moe_sae_1M", "moe_native_neurons", "w_down_svd"),
        title="128E Sparse MoE (Qwen3-30B-A3B, 1.05M SAE)",
        regime="in_dist_cf",
    )

    _place_aligned_badges(
        fig,
        [(ax_a, "A", -0.042), (ax_b, "B", -0.042), (ax_c, "C", -0.042)],
        y_offset=0.042,
    )

    out_path = out_dir / "fig3_transcoders_3paradigms_moe.png"
    return _save_fig(fig, out_path, dpi=dpi, emit_pdf=emit_pdf)


# ===========================================================================
# 6. Figure 4 (Auto-Rendered): Multi-Layer SVA & MIB IOI Circuit Faithfulness
# ===========================================================================


def render_figure4(
    stage1b_dir: Path,
    out_dir: Path,
    *,
    dpi: int = 300,
    emit_pdf: bool = False,
) -> list[Path] | None:
    s1b_path = stage1b_dir / "summary.json"
    if not s1b_path.is_file():
        print(f"[skip] Figure 4: {s1b_path} does not exist yet.", flush=True)
        return None

    summary = load_summary(stage1b_dir)
    curves = summary.get("mib_curves") or []
    if not curves:
        print(f"[skip] Figure 4: no mib_curves in {s1b_path}.", flush=True)
        return None

    curve_map: dict[tuple[str, str, str, str, str], Mapping[str, Any]] = {
        (str(c["model"]), str(c["benchmark"]), str(c["basis"]), str(c["selector"]), str(c["variant"])): c
        for c in curves
    }
    models = sorted({str(c["model"]) for c in curves})
    primary_model = next((m for m in models if "llama" in m.lower()), models[0])

    # Pick a representative SAE/Transcoder basis for the primary model
    avail_bases = sorted({str(c["basis"]) for c in curves if str(c["model"]) == primary_model})
    focus_basis = next((b for b in ("sae_8x", "sae_16k", "transcoder_8x", "transcoder_16k") if b in avail_bases), avail_bases[0])

    sel_groups = [
        "blind",
        "unsup_jlens",
        "atp_prompt_split",
        "relp_prompt_split",
        "ig10_prompt_split",
        "atp_insample",
        "relp_insample",
        "atp_signed",
        "relp_1bwd_ah",
        "ig_10",
    ]
    avail_sels = [s for s in sel_groups if any(c["selector"] == s for c in curves)]

    ceil_map: dict[tuple[str, str], float] = {}
    for um in summary.get("unit_metadata") or []:
        ref_s = um.get("reference_summary") or {}
        if _is_finite(ref_s.get("F_LD_all5")):
            ceil_map[(str(um.get("model", "")), str(um.get("benchmark", "")))] = float(ref_s["F_LD_all5"])

    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.6), gridspec_kw={"wspace": 0.32})
    ax_a, ax_b, ax_c = axes

    def _plot_bench_cpr(ax: plt.Axes, bench: str, title: str) -> None:
        _clean_ax(ax, grid_axis="y")
        ax.set_title(title, pad=10)
        x = np.arange(len(avail_sels), dtype=np.float64)
        w = 0.25
        variants = [
            ("native", "Native", PALETTE["blue"]),
            ("q2pi_D_norm_matched", r"$Q_{2\Pi}$ (match)", PALETTE["amber"]),
            ("pure_noise_norm_matched", "Pure noise (match)", PALETTE["vermilion"]),
        ]
        ax.axhline(0.0, color=PALETTE["charcoal"], lw=0.85, zorder=2)
        ceil_v = ceil_map.get((primary_model, bench))
        if ceil_v is not None and _is_finite(ceil_v):
            ax.axhline(
                ceil_v,
                linestyle="--",
                linewidth=1.2,
                color=PALETTE["slate"],
                label=rf"Full 5-layer ceiling ($F_{{\mathrm{{LD}}}}={ceil_v:.3f}$)",
                zorder=2.5,
            )
        for vi, (var, lbl, col) in enumerate(variants):
            vals = []
            for sel in avail_sels:
                cv = curve_map.get((primary_model, bench, focus_basis, sel, var))
                vals.append(float(cv["CPR"]) if cv and _is_finite(cv.get("CPR")) else 0.0)
            ax.bar(
                x + (vi - 1) * w,
                vals,
                width=w * 0.92,
                color=col,
                edgecolor="white",
                lw=0.45,
                label=lbl,
                zorder=3,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([SELECTOR_LABELS.get(s, s) for s in avail_sels], rotation=32, ha="right", fontsize=7.6)
        ax.set_ylabel("MIB Faithfulness AUC (CPR)")
        ax.legend(loc="upper left", fontsize=7.2, borderpad=0.35, framealpha=0.95)

    short_mdl = primary_model.rsplit("/", 1)[-1]
    _plot_bench_cpr(ax_a, "sva", f"5-Layer SVA Circuit CPR ({short_mdl}, {BASIS_LABELS.get(focus_basis, focus_basis)})")
    _plot_bench_cpr(ax_b, "mib_ioi", f"5-Layer MIB IOI Circuit CPR ({short_mdl}, {BASIS_LABELS.get(focus_basis, focus_basis)})")

    # Panel C: Pure-noise CPR, CPR_KL, and CPR_odd across all selectors (averaged across benchmarks)
    _clean_ax(ax_c, grid_axis="x")
    ax_c.set_title(
        f"Pure-Noise Leakage ({BASIS_LABELS.get(focus_basis, focus_basis)}, SVA+IOI Mean)",
        pad=10,
    )
    y = np.arange(len(avail_sels), dtype=np.float64)
    bh = 0.26
    ax_c.axvline(0.0, color=PALETTE["charcoal"], lw=0.9, zorder=2)

    max_bar_x = 0.45
    for mi, (mkey, mlbl, mcol) in enumerate(
        (
            ("CPR", r"Pure-noise CPR ($F_{\mathrm{LD}}$)", PALETTE["vermilion"]),
            ("CPR_KL", r"Pure-noise CPR ($F_{\mathrm{KL}}$)", PALETTE["amber"]),
            ("CPR_odd", "Pure-noise Odd CPR", PALETTE["purple"]),
        )
    ):
        vals = []
        for sel in avail_sels:
            v_b = []
            for bench in ("sva", "mib_ioi"):
                cv = curve_map.get((primary_model, bench, focus_basis, sel, "pure_noise_norm_matched"))
                if cv and _is_finite(cv.get(mkey)):
                    v_b.append(float(cv[mkey]))
            v_mean = float(np.mean(v_b)) if v_b else 0.0
            vals.append(v_mean)
            max_bar_x = max(max_bar_x, v_mean)
        ax_c.barh(
            y + (1 - mi) * bh,
            vals,
            height=bh * 0.92,
            color=mcol,
            edgecolor="white",
            lw=0.45,
            label=mlbl,
            zorder=3,
        )

    ax_c.set_xlim(-0.025, max(max_bar_x * 1.16, 0.58))
    ax_c.set_yticks(y)
    ax_c.set_yticklabels([SELECTOR_LABELS.get(s, s) for s in avail_sels], fontsize=7.8)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Pure-Noise Faithfulness AUC (Norm-Matched)")
    ax_c.legend(loc="upper right", fontsize=7.4, borderpad=0.35, framealpha=0.95)

    _place_aligned_badges(
        fig,
        [(ax_a, "A", -0.042), (ax_b, "B", -0.042), (ax_c, "C", -0.056)],
        y_offset=0.042,
    )

    out_path = out_dir / "fig4_multilayer_sva_ioi_circuits.png"
    return _save_fig(fig, out_path, dpi=dpi, emit_pdf=emit_pdf)


# ===========================================================================
# 7. CLI Entrypoint
# ===========================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Render 300-DPI publication figures for U1 directly from summary.json / per_item.jsonl."
    )
    p.add_argument(
        "--stage0-dir",
        type=str,
        default="results/attribution_leakage/stage0_v2",
        help="Stage-0 results directory containing summary.json & per_item.jsonl",
    )
    p.add_argument(
        "--stage1a-dir",
        type=str,
        default="results/attribution_leakage/stage1a",
        help="Stage-1A results directory (auto-detected for Figure 3)",
    )
    p.add_argument(
        "--stage1b-dir",
        type=str,
        default="results/attribution_leakage/stage1b",
        help="Stage-1B results directory (auto-detected for Figure 4)",
    )
    p.add_argument(
        "--stage2-dir",
        type=str,
        default="results/attribution_leakage/stage2_moe",
        help="Stage-2 MoE results directory (auto-detected for Figure 3)",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default="studies/attribution_leakage/figures",
        help="Output directory for rendered PNG/PDF figures",
    )
    p.add_argument(
        "--figures",
        type=str,
        default="all",
        help="Comma-separated figure numbers to render (e.g. '1,2' or 'all')",
    )
    p.add_argument("--dpi", type=int, default=300, help="Raster DPI (default: 300)")
    p.add_argument("--pdf", action="store_true", help="Also export vector PDF alongside PNG")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    apply_publication_style()

    out_dir = Path(args.out_dir)
    stage0_dir = Path(args.stage0_dir)
    stage1a_dir = Path(args.stage1a_dir)
    stage1b_dir = Path(args.stage1b_dir)
    stage2_dir = Path(args.stage2_dir)

    if args.figures.strip().lower() == "all":
        want = {1, 2, 3, 4}
    else:
        want = {int(tok.strip()) for tok in args.figures.split(",") if tok.strip()}

    rendered: list[Path] = []
    if 1 in want:
        if (stage0_dir / "summary.json").is_file():
            paths = render_figure1(stage0_dir, out_dir, dpi=args.dpi, emit_pdf=args.pdf)
            rendered.extend(paths)
            print(f"[ok] Figure 1 -> {', '.join(str(p) for p in paths)}", flush=True)
        else:
            print(f"[skip] Figure 1: {stage0_dir / 'summary.json'} not found.", flush=True)

    if 2 in want:
        if (stage0_dir / "summary.json").is_file():
            paths = render_figure2(stage0_dir, out_dir, dpi=args.dpi, emit_pdf=args.pdf)
            rendered.extend(paths)
            print(f"[ok] Figure 2 -> {', '.join(str(p) for p in paths)}", flush=True)
        else:
            print(f"[skip] Figure 2: {stage0_dir / 'summary.json'} not found.", flush=True)

    if 3 in want:
        paths3 = render_figure3(
            stage1a_dir, stage2_dir, out_dir, stage0_dir=stage0_dir, dpi=args.dpi, emit_pdf=args.pdf
        )
        if paths3:
            rendered.extend(paths3)
            print(f"[ok] Figure 3 -> {', '.join(str(p) for p in paths3)}", flush=True)

    if 4 in want:
        paths4 = render_figure4(stage1b_dir, out_dir, dpi=args.dpi, emit_pdf=args.pdf)
        if paths4:
            rendered.extend(paths4)
            print(f"[ok] Figure 4 -> {', '.join(str(p) for p in paths4)}", flush=True)

    print(f"[done] Rendered {len(rendered)} file(s) into {out_dir}", flush=True)


if __name__ == "__main__":
    main()
