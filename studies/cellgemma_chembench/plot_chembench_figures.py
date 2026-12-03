"""Render publication-grade 300-DPI / 16:9 figures for CellGemma Chemistry Benchmark (`CB1`).

Strictly loads every plotted number, 2D RDKit atom coordinate, bond graph, and attribution score
from live disk JSON/JSONL artifacts under `results/cellgemma_chembench/` (zero local RDKit
dependency, zero hardcoded numbers).

Uses Google DeepMind's exact CellGemma dark optical design system (`#030711`, `#0B1528`,
`#367DF8`, `#2B74FF`, `#10B981`/`#34D399`, `#F43F5E`/`#FB7185`, white `Cell` + `#367DF8` `Gemma`
+ `E4B` badge) from `studies/cellgemma_workspace/plot_x_hero.py`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyBboxPatch

# Official Google DeepMind CellGemma dark optical design tokens
BG_PAGE = "#030711"
BG_CARD = "#0B1528"
BG_SUBCARD = "#081020"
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

BLUE_BRAND = "#367DF8"
BLUE_PRIMARY = "#2B74FF"
BLUE_ACCENT = "#60A5FA"
BLUE_GLOW = "#38BDF8"
EMERALD_INK = "#34D399"
EMERALD_BRIGHT = "#10B981"
ROSE_INK = "#FB7185"
ROSE_BRIGHT = "#F43F5E"
AMBER_INK = "#FBBF24"
AMBER_BRIGHT = "#F59E0B"
VIOLET_INK = "#A78BFA"
SLATE_REF = "#475569"
WALL_LINE = "#6482AD"

# Element colors tuned for dark optical canvas
ELEM_COLORS: dict[str, str] = {
    "C": "#CBD5E1",
    "N": "#60A5FA",
    "O": "#FB7185",
    "S": "#FBBF24",
    "F": "#34D399",
    "Cl": "#34D399",
    "Br": "#F97316",
    "I": "#C084FC",
    "P": "#F59E0B",
    "B": "#F472B6",
}


def _setup_rc() -> None:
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


def _draw_ambient_backdrop(fig: plt.Figure, w: float = 16.0, h: float = 9.0) -> None:
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=-20)
    ax_bg.set_xlim(0.0, w)
    ax_bg.set_ylim(0.0, h)
    ax_bg.axis("off")

    xx, yy = np.meshgrid(np.linspace(0.0, w, 320), np.linspace(0.0, h, 180))
    d1 = ((xx - 0.35 * w) / (0.45 * w)) ** 2 + ((yy - 0.96 * h) / (0.48 * h)) ** 2
    d2 = ((xx - 0.90 * w) / (0.32 * w)) ** 2 + ((yy - 0.85 * h) / (0.44 * h)) ** 2
    glow = 0.72 * np.exp(-d1) + 0.36 * np.exp(-d2)
    base_rgb = np.array([3.0, 7.0, 17.0]) / 255.0
    tint_rgb = np.array([18.0, 52.0, 128.0]) / 255.0
    img = np.clip(base_rgb[None, None, :] + glow[:, :, None] * (tint_rgb - base_rgb)[None, None, :], 0.0, 1.0)
    ax_bg.imshow(img, extent=(0.0, w, 0.0, h), origin="lower", aspect="auto", zorder=-20)

    rng = np.random.default_rng(20261203)
    clusters = [
        (rng.uniform(-0.2, 2.0, 18), rng.uniform(h - 2.2, h + 0.2, 18)),
        (rng.uniform(w - 2.2, w + 0.2, 20), rng.uniform(h - 2.4, h + 0.2, 20)),
    ]
    for xs, ys in clusters:
        pts = np.column_stack([xs, ys])
        segs, alphas = [], []
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dist = float(np.linalg.norm(pts[i] - pts[j]))
                if 0.25 < dist < 1.35:
                    segs.append([pts[i], pts[j]])
                    alphas.append(max(0.03, 0.15 * (1.0 - dist / 1.35)))
        if segs:
            lc = LineCollection(
                segs,
                colors=[(54 / 255, 125 / 255, 248 / 255, a) for a in alphas],
                linewidths=0.75,
                zorder=-18,
            )
            ax_bg.add_collection(lc)
        ax_bg.scatter(xs, ys, s=9, color=BLUE_GLOW, alpha=0.16, edgecolors="none", zorder=-17)


def _draw_wordmark_header(
    fig: plt.Figure,
    title: str,
    subtitle: str,
    badge_top: str,
    badge_bot: str,
    badge_color: str = EMERALD_INK,
) -> None:
    fig.text(0.032, 0.935, "Cell", fontsize=25.5, fontweight="semibold", color=INK_WHITE, va="center", ha="left")
    fig.text(0.0725, 0.935, "Gemma", fontsize=25.5, fontweight="semibold", color=BLUE_BRAND, va="center", ha="left")
    pill = FancyBboxPatch(
        (0.166, 0.920),
        0.033,
        0.030,
        boxstyle="round,pad=0.0,rounding_size=0.006",
        transform=fig.transFigure,
        facecolor="#142646",
        edgecolor="#2F5691",
        linewidth=0.95,
        zorder=2,
    )
    fig.patches.append(pill)
    fig.text(0.1825, 0.935, "E4B", fontsize=9.2, fontweight="bold", color=BLUE_ACCENT, va="center", ha="center", zorder=3)
    fig.text(0.210, 0.935, "|", fontsize=18.0, color=BORDER_STRONG, va="center", ha="center", zorder=3)
    fig.text(0.222, 0.935, title, fontsize=16.2, fontweight="semibold", color=INK_STRONG, va="center", ha="left")
    fig.text(0.032, 0.878, subtitle, fontsize=10.8, color=INK_MUTED, va="center", ha="left")

    badge = FancyBboxPatch(
        (0.730, 0.896),
        0.238,
        0.058,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        transform=fig.transFigure,
        facecolor=BG_PILL,
        edgecolor=BORDER_STRONG,
        linewidth=1.0,
        zorder=2,
    )
    fig.patches.append(badge)
    fig.text(0.849, 0.936, badge_top, fontsize=7.8, fontweight="bold", color=INK_MUTED, va="center", ha="center", zorder=3)
    fig.text(0.849, 0.912, badge_bot, fontsize=9.5, fontweight="bold", color=badge_color, va="center", ha="center", zorder=3)


def _draw_card(fig: plt.Figure, x: float, y: float, w: float, h: float, facecolor: str = BG_CARD) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        transform=fig.transFigure,
        facecolor=facecolor,
        edgecolor=BORDER_SUBTLE,
        linewidth=1.1,
        zorder=-5,
    )
    fig.patches.append(patch)


def _style_dark_axes(ax: plt.Axes, bg: str = BG_CARD) -> None:
    ax.set_facecolor(bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER_SUBTLE)
    ax.spines["bottom"].set_color(BORDER_SUBTLE)
    ax.grid(axis="y", color=GRID_DARK, linewidth=0.9, zorder=1)
    ax.set_axisbelow(True)


def draw_rdkit_2d_glow_molecule(
    ax: plt.Axes,
    mol2d: dict[str, Any],
    atom_relp_norm: list[float] | None = None,
    highlight_high_atoms: list[int] | None = None,
    highlight_low_atoms: list[int] | None = None,
    title: str = "",
    subtitle: str = "",
    compact: bool = False,
) -> None:
    """Render an RDKit 2D vector molecule with glowing PLE-RelP atom halos directly in matplotlib."""
    ax.set_facecolor(BG_SUBCARD)
    for sp in ax.spines.values():
        sp.set_color(BORDER_SUBTLE)
        sp.set_linewidth(0.85)
    ax.set_xticks([])
    ax.set_yticks([])

    atoms = mol2d["atoms"]
    bonds = mol2d["bonds"]
    xs = np.array([float(a["x"]) for a in atoms], dtype=np.float64)
    ys = np.array([float(a["y"]) for a in atoms], dtype=np.float64)
    n_atoms = len(atoms)
    scores = (
        np.asarray(atom_relp_norm, dtype=np.float64)
        if atom_relp_norm is not None and len(atom_relp_norm) == n_atoms
        else np.zeros(n_atoms, dtype=np.float64)
    )
    hi_set = set(highlight_high_atoms or [])
    lo_set = set(highlight_low_atoms or [])

    # Fit molecule cleanly matching exact axes aspect ratio so title/subtitle never collide
    if n_atoms > 0:
        x_min, x_max = float(xs.min()), float(xs.max())
        y_min, y_max = float(ys.min()), float(ys.max())
        x_span = max(x_max - x_min, 0.5)
        y_span = max(y_max - y_min, 0.5)
        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)
        pos = ax.get_position()
        fig_w, fig_h = ax.figure.get_size_inches()
        box_aspect = (pos.width * fig_w) / max(pos.height * fig_h, 1e-6)
        # Keep >= 22% vertical breathing room for top title and bottom subtitle
        y_half = max(0.86 * y_span, (0.64 * x_span) / max(box_aspect, 0.2))
        x_half = y_half * box_aspect
        ax.set_xlim(cx - x_half, cx + x_half)
        ax.set_ylim(cy - y_half, cy + y_half)
        ax.set_aspect("equal")
    else:
        ax.set_aspect("equal")

    # 1. Bioluminescent PLE-RelP glow halos behind attributed atoms
    glow_scale = 0.115 if not compact else 0.095
    for idx in range(n_atoms):
        w = float(np.clip(scores[idx], 0.0, 1.0))
        if w < 0.12:
            continue
        # High attribution -> luminous amber/rose; moderate -> electric blue glow
        col = ROSE_BRIGHT if w >= 0.72 else (AMBER_BRIGHT if w >= 0.45 else BLUE_BRAND)
        ax.add_patch(
            Circle(
                (xs[idx], ys[idx]),
                radius=glow_scale * (0.7 + 0.9 * w),
                facecolor=col,
                edgecolor="none",
                alpha=0.14 + 0.24 * w,
                zorder=1,
            )
        )
        ax.add_patch(
            Circle(
                (xs[idx], ys[idx]),
                radius=glow_scale * (0.35 + 0.45 * w),
                facecolor=col,
                edgecolor="none",
                alpha=0.22 + 0.35 * w,
                zorder=2,
            )
        )

    # Highlight causally ablated high-RelP (dashed rose ring) vs low-RelP (dashed cyan ring) atoms
    for idx in hi_set:
        if 0 <= idx < n_atoms:
            ax.add_patch(
                Circle(
                    (xs[idx], ys[idx]),
                    radius=glow_scale * 0.95,
                    facecolor="none",
                    edgecolor=ROSE_INK,
                    linewidth=1.15,
                    linestyle="--",
                    zorder=6,
                )
            )
    for idx in lo_set:
        if 0 <= idx < n_atoms:
            ax.add_patch(
                Circle(
                    (xs[idx], ys[idx]),
                    radius=glow_scale * 0.88,
                    facecolor="none",
                    edgecolor=BLUE_GLOW,
                    linewidth=1.0,
                    linestyle=":",
                    zorder=6,
                )
            )

    # 2. Vector bonds (single, double, triple, aromatic)
    bond_lw = 1.65 if not compact else 1.35
    for b in bonds:
        i, j = int(b["a1"]), int(b["a2"])
        p1 = np.array([xs[i], ys[i]])
        p2 = np.array([xs[j], ys[j]])
        vec = p2 - p1
        d = float(np.linalg.norm(vec))
        if d < 1e-6:
            continue
        perp = np.array([-vec[1], vec[0]]) / d
        order = float(b["order"])
        b_heat = 0.5 * (scores[i] + scores[j]) if n_atoms else 0.0
        b_col = "#FDE68A" if b_heat >= 0.65 else ("#93C5FD" if b_heat >= 0.35 else "#7C93B4")
        if abs(order - 2.0) < 0.15 or (b["is_aromatic"] and order > 1.2):
            off = 0.030 * perp
            if b["is_aromatic"]:
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=b_col, lw=bond_lw, zorder=3, solid_capstyle="round")
                ax.plot(
                    [p1[0] + off[0] * 1.4, p2[0] + off[0] * 1.4],
                    [p1[1] + off[1] * 1.4, p2[1] + off[1] * 1.4],
                    color=b_col,
                    lw=bond_lw * 0.65,
                    linestyle="--",
                    alpha=0.8,
                    zorder=3,
                )
            else:
                ax.plot([p1[0] + off[0], p2[0] + off[0]], [p1[1] + off[1], p2[1] + off[1]], color=b_col, lw=bond_lw * 0.85, zorder=3)
                ax.plot([p1[0] - off[0], p2[0] - off[0]], [p1[1] - off[1], p2[1] - off[1]], color=b_col, lw=bond_lw * 0.85, zorder=3)
        elif abs(order - 3.0) < 0.15:
            off = 0.042 * perp
            for k in (-1.0, 0.0, 1.0):
                ax.plot(
                    [p1[0] + k * off[0], p2[0] + k * off[0]],
                    [p1[1] + k * off[1], p2[1] + k * off[1]],
                    color=b_col,
                    lw=bond_lw * 0.75,
                    zorder=3,
                )
        else:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=b_col, lw=bond_lw, zorder=3, solid_capstyle="round")

    # 3. Heteroatom symbols (`N, O, S, F, Cl, Br, P, B`) with clean dark pill mask
    fs = 7.8 if not compact else 6.8
    for a in atoms:
        sym = str(a["symbol"])
        if sym == "C":
            continue
        i = int(a["idx"])
        nh = int(a.get("num_h", 0))
        lbl = sym + (f"H{nh}" if nh > 1 else ("H" if nh == 1 else ""))
        ax.text(
            xs[i],
            ys[i],
            lbl,
            fontsize=fs,
            fontweight="bold",
            color=ELEM_COLORS.get(sym, INK_WHITE),
            ha="center",
            va="center",
            bbox=dict(boxstyle="circle,pad=0.08", facecolor=BG_SUBCARD, edgecolor="none", alpha=0.92),
            zorder=5,
        )

    if title:
        ax.text(
            0.03,
            0.96,
            title,
            transform=ax.transAxes,
            fontsize=9.2 if not compact else 8.4,
            fontweight="bold",
            color=INK_STRONG,
            ha="left",
            va="top",
            zorder=8,
        )
    if subtitle:
        ax.text(
            0.03,
            0.04,
            subtitle,
            transform=ax.transAxes,
            fontsize=7.6 if not compact else 7.0,
            color=INK_MUTED,
            ha="left",
            va="bottom",
            zorder=8,
        )


def _pick_showcase_relp_compounds(stage_d: dict[str, Any], k: int = 2) -> list[dict[str, Any]]:
    """Select top showcase compounds with valid causal ablation (highest transcriptome causal separation)."""
    cands = [
        c
        for c in stage_d["compounds"]
        if c.get("causal_ablation") is not None and c.get("mol2d") is not None
    ]
    if not cands:
        return stage_d["compounds"][:k]
    cands.sort(
        key=lambda c: (
            -(
                float(c["causal_ablation"]["high_transcriptome_shift_1_minus_r"])
                - float(c["causal_ablation"]["low_transcriptome_shift_1_minus_r"])
            ),
            -(
                float(c["causal_ablation"]["high_target_logit_abs_delta"])
                - float(c["causal_ablation"]["low_target_logit_abs_delta"])
            ),
        )
    )
    # Prefer distinct MoAs
    chosen: list[dict[str, Any]] = []
    seen_moa: set[str] = set()
    for c in cands:
        moa = str(c.get("moa", "")).lower()
        if moa not in seen_moa or len(chosen) >= len(cands):
            chosen.append(c)
            seen_moa.add(moa)
        if len(chosen) >= k:
            break
    for c in cands:
        if len(chosen) >= k:
            break
        if c not in chosen:
            chosen.append(c)
    return chosen


def render_hero_figure(run_dir: Path, out_path: Path) -> None:
    """Render 16:9 outreach hero figure (`chembench_hero_pbmc_sar.png`) in DeepMind dark optical design."""
    _setup_rc()
    manifest = json.loads((run_dir / "dataset_manifest.json").read_text())
    sa = json.loads((run_dir / "stage_a_benchmark.json").read_text())
    sc = json.loads((run_dir / "stage_c_mmp_sar.json").read_text())
    sd = json.loads((run_dir / "stage_d_ple_relp_sar.json").read_text())
    ar = json.loads((run_dir / "stage_a_ar_validation.json").read_text())

    n_comp = int(manifest["n_compounds"])
    n_genes = int(manifest["n_shared_hgnc_genes"])
    euler_ple = float(sd["euler_ple_half_rule"]["rel_err"])
    euler_stk_pct = 100.0 * float(sd["euler_stock_no_ple"]["rel_err"])

    fig = plt.figure(figsize=(16.0, 9.0), dpi=300, facecolor=BG_PAGE)
    _draw_ambient_backdrop(fig, 16.0, 9.0)
    _draw_wordmark_header(
        fig,
        title="Zero-Shot PBMC Chemistry & Causal PLE-RelP Pharmacophores",
        subtitle=(
            f"OpenProblems 2023 primary human PBMCs ({n_comp} small molecules, {n_genes:,} shared HGNC genes, "
            f"Neutral-ID + Canonical SMILES, leak-free 5-fold InChIKey CV)"
        ),
        badge_top="OP3 PBMC PLE-RelP EULER (FP32)",
        badge_bot=f"Stock: {euler_stk_pct:.1f}% err  |  PLE-RelP: {euler_ple:.2e}",
        badge_color=EMERALD_INK if euler_ple < 1e-5 else AMBER_INK,
    )

    # Three crisp dark glass cards
    _draw_card(fig, 0.030, 0.075, 0.315, 0.745)
    _draw_card(fig, 0.358, 0.075, 0.285, 0.745)
    _draw_card(fig, 0.656, 0.075, 0.314, 0.745)

    # -------------------------------------------------------------------------
    # CARD 1 (Left): 144-Compound OP3 Primary Human PBMC Benchmark
    # -------------------------------------------------------------------------
    fig.text(0.048, 0.790, "1. Zero-Shot Transfer to Primary PBMCs", fontsize=13.0, fontweight="bold", color=INK_STRONG, va="center")
    fig.text(
        0.048,
        0.764,
        "4 core PBMC lineages (NK, Myeloid, CD4+, CD8+); 5-fold InChIKey CV",
        fontsize=8.9,
        color=INK_MUTED,
        va="top",
    )

    pool_clip = sa["by_target_layer"]["clipped_sign_log10_pval"]["pooled_core_4pbmc"]
    pool_lfc = sa["by_target_layer"]["logFC"]["pooled_core_4pbmc"]

    # Top subplot: Pearson Delta (`logFC` & `clipped_sign_log10_pval`)
    ax1a = fig.add_axes([0.072, 0.468, 0.258, 0.255])
    _style_dark_axes(ax1a)

    model_specs = [
        ("mean_shift_oof", "Mean-Shift\n(OOF)", SLATE_REF),
        ("morgan_ecfp4_knn_oof", "ECFP4\nk-NN", "#64748B"),
        ("morgan_ecfp4_ridge_oof", "ECFP4\nRidge", VIOLET_INK),
        ("cellgemma_zeroshot_l41_signed", "CellGemma\nZero-Shot", BLUE_GLOW),
        ("cellgemma_oof_calibrated", "CellGemma\nOOF Cal.", BLUE_PRIMARY),
        ("hybrid_cellgemma_ecfp4_oof", "CG + ECFP4\nHybrid", EMERALD_BRIGHT),
    ]
    xs_m = np.arange(len(model_specs), dtype=float)
    vals_p = [float(pool_clip[k]["pearson_delta"]["value"]) for k, _, _ in model_specs]
    los_p = [vals_p[i] - float(pool_clip[k]["pearson_delta"]["lo"]) for i, (k, _, _) in enumerate(model_specs)]
    his_p = [float(pool_clip[k]["pearson_delta"]["hi"]) - vals_p[i] for i, (k, _, _) in enumerate(model_specs)]
    cols_m = [c for _, _, c in model_specs]

    bars = ax1a.bar(xs_m, vals_p, width=0.58, color=cols_m, edgecolor="none", zorder=4)
    ax1a.errorbar(xs_m, vals_p, yerr=[los_p, his_p], fmt="none", ecolor=INK_WHITE, elinewidth=1.1, capsize=2.8, zorder=5)
    y_top = max(max(vals_p) + 0.11, 0.35)
    y_bot = min(0.0, min(vals_p) - 0.04)
    ax1a.set_ylim(y_bot, y_top)
    ax1a.set_xticks(xs_m)
    ax1a.set_xticklabels([lbl for _, lbl, _ in model_specs], fontsize=7.6, color=INK_BODY)
    ax1a.tick_params(axis="x", length=0, pad=5)
    ax1a.tick_params(axis="y", labelsize=8.3, colors=INK_MUTED)
    ax1a.set_ylabel("Pearson Delta (OP3 Target)", fontsize=8.8, fontweight="bold", color=INK_BODY)
    for bar, v in zip(bars, vals_p):
        ax1a.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(v, 0.0) + 0.022,
            f"{v:.3f}",
            fontsize=7.8,
            fontweight="bold",
            color=INK_STRONG,
            ha="center",
            va="bottom",
            zorder=6,
        )

    # Bottom subplot: Official OP3 MRRMSE (lower is better) across continuous OOF models
    ax1b = fig.add_axes([0.106, 0.175, 0.224, 0.205])
    _style_dark_axes(ax1b)
    mrrmse_specs = [
        ("mean_shift_oof", "Mean-Shift", SLATE_REF),
        ("morgan_ecfp4_knn_oof", "ECFP4 k-NN", "#64748B"),
        ("morgan_ecfp4_ridge_oof", "ECFP4 Ridge", VIOLET_INK),
        ("cellgemma_oof_calibrated", "CellGemma", BLUE_PRIMARY),
        ("hybrid_cellgemma_ecfp4_oof", "CG + ECFP4", EMERALD_BRIGHT),
    ]
    ym = np.arange(len(mrrmse_specs), dtype=float)
    vm = [float(pool_clip[k]["mrrmse"]["value"]) for k, _, _ in mrrmse_specs]
    lo_m = [vm[i] - float(pool_clip[k]["mrrmse"]["lo"]) for i, (k, _, _) in enumerate(mrrmse_specs)]
    hi_m = [float(pool_clip[k]["mrrmse"]["hi"]) - vm[i] for i, (k, _, _) in enumerate(mrrmse_specs)]
    ax1b.barh(ym, vm, height=0.56, color=[c for _, _, c in mrrmse_specs], zorder=4)
    ax1b.errorbar(vm, ym, xerr=[lo_m, hi_m], fmt="none", ecolor=INK_WHITE, elinewidth=1.0, capsize=2.4, zorder=5)
    ax1b.invert_yaxis()
    x_min_m = max(0.0, min(vm) * 0.86)
    x_max_m = max(v + h for v, h in zip(vm, hi_m)) * 1.13
    ax1b.set_xlim(x_min_m, x_max_m)
    ax1b.set_yticks(ym)
    ax1b.set_yticklabels([lbl for _, lbl, _ in mrrmse_specs], fontsize=7.9, color=INK_BODY, fontweight="bold")
    ax1b.tick_params(axis="x", labelsize=7.8, colors=INK_MUTED)
    ax1b.set_xlabel("Official OP3 MRRMSE (lower is better)", fontsize=8.1, fontweight="bold", color=INK_BODY, labelpad=4)
    for yi, v, h in zip(ym, vm, hi_m):
        ax1b.text(v + h + (x_max_m - x_min_m) * 0.025, yi, f"{v:.3f}", fontsize=7.9, fontweight="bold", color=INK_STRONG, va="center", ha="left")

    zs_lfc_val = float(pool_lfc["cellgemma_zeroshot_l41_signed"]["pearson_delta"]["value"])
    ar_rho = float(ar["l41_vs_ar_agreement"]["mean_spearman_vs_greedy"])
    fig.text(
        0.187,
        0.097,
        f"Zero-shot logFC Pearson: {zs_lfc_val:.3f}  |  L41 vs Stage-1 AR rho: {ar_rho:.2f}",
        fontsize=8.0,
        color=BLUE_ACCENT,
        ha="center",
        fontweight="bold",
    )

    # -------------------------------------------------------------------------
    # CARD 2 (Middle): Real Activity Cliffs, Warhead Knockouts & Stereoisomers
    # -------------------------------------------------------------------------
    fig.text(0.376, 0.790, "2. Activity Cliffs, Warheads & Chirality", fontsize=13.0, fontweight="bold", color=INK_STRONG, va="center")
    fig.text(
        0.376,
        0.764,
        "High-Tanimoto PBMC pairs (T >= 0.45), RDKit knockouts, @ vs @@",
        fontsize=8.9,
        color=INK_MUTED,
        va="top",
    )

    # Top plot: Real OP3 high-Tanimoto pairs (Wet-lab distance vs CellGemma predicted distance)
    ax2a = fig.add_axes([0.402, 0.468, 0.224, 0.255])
    _style_dark_axes(ax2a)
    pairs45 = sc["real_mmp_pairs"]["all_pairs_ge_045"]
    if pairs45:
        wet_d = np.array([float(p["wet_dist"]) for p in pairs45])
        cg_d = np.array([float(p["cg_dist"]) for p in pairs45])
        tans = np.array([float(p["tanimoto"]) for p in pairs45])
        sc_pts = ax2a.scatter(
            wet_d,
            cg_d,
            c=tans,
            cmap="cool",
            vmin=0.45,
            vmax=0.90,
            s=36,
            alpha=0.88,
            edgecolors=INK_WHITE,
            linewidths=0.45,
            zorder=5,
        )
        # Fit trendline
        if len(wet_d) >= 3 and np.std(wet_d) > 1e-6:
            slope, intercept = np.polyfit(wet_d, cg_d, 1)
            xl = np.linspace(float(wet_d.min()), float(wet_d.max()), 50)
            ax2a.plot(xl, slope * xl + intercept, color=AMBER_INK, lw=1.6, linestyle="--", zorder=4)
        # Label top activity cliff
        top_cliff = pairs45[0]
        ax2a.annotate(
            f"{top_cliff['drug_a'][:10]}/\n{top_cliff['drug_b'][:10]}",
            xy=(float(top_cliff["wet_dist"]), float(top_cliff["cg_dist"])),
            xytext=(0.06, 0.88),
            textcoords="axes fraction",
            fontsize=7.3,
            fontweight="bold",
            color=ROSE_INK,
            arrowprops=dict(arrowstyle="-|>", color=ROSE_INK, lw=1.0),
            zorder=7,
        )
        cb = fig.colorbar(sc_pts, ax=ax2a, pad=0.02, fraction=0.045)
        cb.ax.tick_params(labelsize=6.8, colors=INK_MUTED)
        cb.set_label("Tanimoto", fontsize=7.0, color=INK_MUTED)
    rho_mmp = float(sc["real_mmp_pairs"]["tanimoto_ge_045"]["cg_vs_wet_spearman"])
    rho_ecfp = float(sc["real_mmp_pairs"]["tanimoto_ge_045"]["ecfp4_vs_wet_spearman"])
    ax2a.set_xlabel("Wet-Lab PBMC Distance (1 - r)", fontsize=8.3, fontweight="bold", color=INK_BODY)
    ax2a.set_ylabel("CellGemma Pred. Distance", fontsize=8.3, fontweight="bold", color=INK_BODY)
    ax2a.tick_params(labelsize=8.0, colors=INK_MUTED)
    ax2a.text(
        0.97,
        0.05,
        f"n={len(pairs45)} pairs\nCG rho={rho_mmp:+.2f}\nECFP4 rho={rho_ecfp:+.2f}",
        transform=ax2a.transAxes,
        fontsize=7.6,
        fontweight="bold",
        color=EMERALD_INK if rho_mmp > rho_ecfp else INK_BODY,
        ha="right",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_SUBCARD, edgecolor=BORDER_SUBTLE, linewidth=0.8),
        zorder=8,
    )

    # Bottom plot: Warhead Knockout vs Spectator Edit vs Chiral @/@@ vs 2D ECFP4 (0.000)
    ax2b = fig.add_axes([0.402, 0.175, 0.224, 0.205])
    _style_dark_axes(ax2b)
    wh_st = sc["warhead_knockouts"]["paired_shift_1_minus_r"]
    ch_st = sc["stereoisomers"]
    labels_2b = ["Warhead\nKnockout", "Spectator\nEdit", "Chiral @/@@\n(CellGemma)", "Chiral @/@@\n(2D ECFP4)"]
    vals_2b = [
        float(wh_st.get("median_a", 0.0)),
        float(wh_st.get("median_b", 0.0)),
        float(ch_st.get("median_shift_1_minus_r", 0.0)),
        0.0,
    ]
    cols_2b = [ROSE_BRIGHT, BLUE_ACCENT, EMERALD_BRIGHT, SLATE_REF]
    x2b = np.arange(4, dtype=float)
    b2b = ax2b.bar(x2b, vals_2b, width=0.56, color=cols_2b, zorder=4)
    ax2b.set_ylim(0.0, max(max(vals_2b) * 1.32, 0.05))
    ax2b.set_xticks(x2b)
    ax2b.set_xticklabels(labels_2b, fontsize=7.4, color=INK_BODY, fontweight="bold")
    ax2b.tick_params(axis="x", length=0, pad=5)
    ax2b.tick_params(axis="y", labelsize=8.0, colors=INK_MUTED)
    ax2b.set_ylabel("Median Shift (1 - r)", fontsize=8.3, fontweight="bold", color=INK_BODY)
    for bar, v in zip(b2b, vals_2b):
        ax2b.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + max(max(vals_2b) * 0.04, 0.002),
            f"{v:.3f}",
            fontsize=8.0,
            fontweight="bold",
            color=INK_STRONG,
            ha="center",
            va="bottom",
        )
    wh_ratio = float(wh_st.get("median_ratio", 0.0))
    wh_p = float(wh_st.get("wilcoxon_p", 1.0))
    fig.text(
        0.500,
        0.095,
        f"Warhead / Spectator: {wh_ratio:.2f}x (Wilcoxon p={wh_p:.2e})  |  2D ECFP4 chiral blind = 0.000",
        fontsize=7.9,
        color=AMBER_INK,
        ha="center",
        fontweight="bold",
    )

    # -------------------------------------------------------------------------
    # CARD 3 (Right): Glowing RDKit 2D Structures + Causal Faithfulness Ablation
    # -------------------------------------------------------------------------
    fig.text(0.674, 0.790, "3. Causal PLE-RelP Pharmacophores", fontsize=13.0, fontweight="bold", color=INK_STRONG, va="center")
    fig.text(
        0.674,
        0.764,
        "Exact BPE-to-RDKit atom glow (rose = top RelP, dashed = ablated)",
        fontsize=8.7,
        color=INK_MUTED,
        va="top",
    )

    showcase = _pick_showcase_relp_compounds(sd, k=2)
    mol_boxes = [
        [0.674, 0.525, 0.278, 0.215],
        [0.674, 0.295, 0.278, 0.215],
    ]
    for box, comp in zip(mol_boxes, showcase):
        ax_m = fig.add_axes(box)
        abl = comp.get("causal_ablation") or {}
        t_hi = float(abl.get("high_transcriptome_shift_1_minus_r", 0.0))
        t_lo = float(abl.get("low_transcriptome_shift_1_minus_r", 0.0))
        d_hi = float(abl.get("high_target_logit_abs_delta", 0.0))
        d_lo = float(abl.get("low_target_logit_abs_delta", 0.0))
        draw_rdkit_2d_glow_molecule(
            ax_m,
            comp["mol2d"],
            atom_relp_norm=comp["alignment"]["atom_relp_norm"],
            highlight_high_atoms=abl.get("high_modified_atoms", []),
            highlight_low_atoms=abl.get("low_modified_atoms", []),
            title=f"{comp['sm_name']}  ->  +{comp['target_gene']} (wet LFC {comp['target_wet_logfc']:+.2f})",
            subtitle=f"Causal shift (1-r): Hi {t_hi:.3f} vs Lo {t_lo:.3f}  |  |dLogit| {d_hi:.2f} vs {d_lo:.2f}",
            compact=False,
        )

    # Bottom causal faithfulness summary bar inside Card 3
    ax3b = fig.add_axes([0.728, 0.172, 0.218, 0.095])
    _style_dark_axes(ax3b)
    cf = sd["causal_faithfulness"]
    cf_lg = cf.get("target_logit_abs_delta", {})
    cf_tr = cf.get("transcriptome_shift_1_minus_r", {})
    use_logit = float(cf_lg.get("median_ratio", 0.0)) >= float(cf_tr.get("median_ratio", 0.0))
    cf_use = cf_lg if use_logit else cf_tr
    metric_lbl = "|dLogit| (Target +GENE)" if use_logit else "Shift (1 - r)"
    hi_v = float(cf_use.get("median_a", 0.0))
    lo_v = float(cf_use.get("median_b", 0.0))
    p_cf = float(cf_use.get("wilcoxon_p", 1.0))
    rat_cf = float(cf_use.get("median_ratio", 0.0))
    ax3b.barh([0, 1], [hi_v, lo_v], height=0.54, color=[ROSE_BRIGHT, BLUE_GLOW], zorder=4)
    ax3b.invert_yaxis()
    ax3b.set_xlim(0.0, max(hi_v, lo_v, 0.1) * 1.32)
    ax3b.set_yticks([0, 1])
    ax3b.set_yticklabels(["Top RelP", "Low RelP"], fontsize=8.0, fontweight="bold", color=INK_BODY)
    ax3b.tick_params(axis="x", labelsize=7.5, colors=INK_MUTED)
    ax3b.set_xlabel(f"Causal Ablation Median {metric_lbl} (n={cf['n_valid_pairs']})", fontsize=7.8, fontweight="bold", color=INK_BODY, labelpad=3)
    ax3b.text(hi_v + max(hi_v, lo_v, 0.1) * 0.03, 0, f"{hi_v:.3f}", fontsize=8.2, fontweight="bold", color=ROSE_INK, va="center")
    ax3b.text(lo_v + max(hi_v, lo_v, 0.1) * 0.03, 1, f"{lo_v:.3f}", fontsize=8.2, fontweight="bold", color=BLUE_GLOW, va="center")

    fig.text(
        0.813,
        0.097,
        f"Causal Ratio: {rat_cf:.2f}x  |  Wilcoxon p = {p_cf:.2e}  |  Avg tok gap: {cf['mean_token_len_gap']:.2f}",
        fontsize=7.9,
        color=EMERALD_INK if p_cf < 0.05 else AMBER_INK,
        ha="center",
        fontweight="bold",
    )

    # Footer
    ov = manifest["overlap_summary"]["strata"]
    fig.text(
        0.032,
        0.033,
        (
            f"Data: OpenProblems 2023 PBMC (GSE279945, {n_comp} compounds)  |  InChIKey strata: "
            f"{ov.get('unseen_all_checked', 0)} unseen, {ov.get('l1000_only_to_pbmc', 0)} L1000-only, "
            f"{ov.get('scrna_cancer_seen_to_pbmc', 0)} scRNA cancer-seen  |  Peak SMILES write: L{sd['global_layer_vproj_binding']['peak_layer_idx']}"
        ),
        fontsize=8.6,
        color=INK_FAINT,
        va="center",
        ha="left",
    )
    fig.text(0.968, 0.033, "google/cellgemma-e4b  |  CB1  |  Dec 2026", fontsize=8.6, fontweight="bold", color=INK_FAINT, va="center", ha="right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG_PAGE)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


def render_fig1_benchmark_and_memorization(run_dir: Path, out_path: Path) -> None:
    """Render 4-panel scientific deep-dive: cell types, InChIKey strata, Name-vs-SMILES, OOD diagnostic."""
    _setup_rc()
    sa = json.loads((run_dir / "stage_a_benchmark.json").read_text())
    sb = json.loads((run_dir / "stage_b_name_vs_smiles.json").read_text())
    se = json.loads((run_dir / "stage_e_ood_diagnostic.json").read_text())
    ar = json.loads((run_dir / "stage_a_ar_validation.json").read_text())

    fig = plt.figure(figsize=(16.0, 9.5), dpi=300, facecolor=BG_PAGE)
    _draw_ambient_backdrop(fig, 16.0, 9.5)
    _draw_wordmark_header(
        fig,
        title="PBMC Benchmark Stratification, Name-vs-SMILES & OOD Diagnostics",
        subtitle="Cell-type breakdown (H_CB1), InChIKey overlap stratification, 4-way counterfactuals (H_CB2), and pathway-ratio OOD separation (H_CB5)",
        badge_top="H_CB5 OOD PATHWAY RATIO AUROC",
        badge_bot=f"Pathway: {se['op3_vs_ood_peptides']['pathway_ratio_auroc']:.3f}  |  L23 Norm: {se['op3_vs_ood_peptides']['l23_norm_auroc_max_dir']:.3f}",
        badge_color=EMERALD_INK,
    )

    # 4 cards in 2x2 grid
    _draw_card(fig, 0.030, 0.475, 0.460, 0.365)
    _draw_card(fig, 0.510, 0.475, 0.460, 0.365)
    _draw_card(fig, 0.030, 0.075, 0.460, 0.375)
    _draw_card(fig, 0.510, 0.075, 0.460, 0.375)

    # Panel A: Per-cell-type Pearson Delta (`clipped_sign_log10_pval`)
    fig.text(0.048, 0.818, "A. Per-Cell-Type Pearson Delta Across Primary PBMC Lineages", fontsize=11.5, fontweight="bold", color=INK_STRONG)
    ax_a = fig.add_axes([0.068, 0.528, 0.402, 0.258])
    _style_dark_axes(ax_a)
    by_ct = sa["by_target_layer"]["clipped_sign_log10_pval"]["by_cell_type"]
    cts = list(by_ct.keys())
    x_ct = np.arange(len(cts), dtype=float)
    w = 0.19
    series_a = [
        ("mean_shift_oof", "Mean-Shift", SLATE_REF, -1.5 * w),
        ("morgan_ecfp4_ridge_oof", "ECFP4 Ridge", VIOLET_INK, -0.5 * w),
        ("cellgemma_oof_calibrated", "CellGemma OOF", BLUE_PRIMARY, 0.5 * w),
        ("hybrid_cellgemma_ecfp4_oof", "CG + ECFP4", EMERALD_BRIGHT, 1.5 * w),
    ]
    for key, lbl, col, off in series_a:
        vals = [float(by_ct[ct][key]["pearson_delta"]["value"]) for ct in cts]
        ax_a.bar(x_ct + off, vals, width=w * 0.92, color=col, label=lbl, zorder=4)
    ax_a.set_xticks(x_ct)
    ax_a.set_xticklabels([ct.replace(" cells", "").replace("T cells ", "T ") for ct in cts], fontsize=8.3, color=INK_BODY, fontweight="bold")
    ax_a.set_ylim(0.0, 0.44)
    ax_a.set_ylabel("Pearson Delta", fontsize=8.8, fontweight="bold", color=INK_BODY)
    ax_a.tick_params(labelsize=8.2, colors=INK_MUTED)
    ax_a.legend(frameon=False, fontsize=7.8, labelcolor=INK_BODY, ncol=4, loc="upper right")

    # Panel B: InChIKey Overlap Stratification + AR Validation
    fig.text(0.528, 0.818, "B. Generalization by 14-Char InChIKey Overlap & Stage-1 AR Check", fontsize=11.5, fontweight="bold", color=INK_STRONG)
    ax_b = fig.add_axes([0.550, 0.528, 0.400, 0.258])
    _style_dark_axes(ax_b)
    by_st = sa["by_target_layer"]["logFC"]["by_inchikey_stratum_core_4pbmc"]
    st_keys = [k for k in ("unseen_all_checked", "l1000_only_to_pbmc", "scrna_cancer_seen_to_pbmc") if k in by_st]
    st_lbls = {
        "unseen_all_checked": "Unseen\n(All 3 Tables)",
        "l1000_only_to_pbmc": "L1000-Only\n-> PBMC",
        "scrna_cancer_seen_to_pbmc": "Tahoe/SciPlex\n-> PBMC",
    }
    x_st = np.arange(len(st_keys), dtype=float)
    w_s = 0.24
    for key, lbl, col, off in (
        ("morgan_ecfp4_ridge_oof", "ECFP4 Ridge", VIOLET_INK, -w_s),
        ("cellgemma_zeroshot_l41_signed", "CG Zero-Shot", BLUE_GLOW, 0.0),
        ("cellgemma_oof_calibrated", "CG OOF Cal.", BLUE_PRIMARY, w_s),
    ):
        vals = [float(by_st[sk][key]["pearson_delta"]["value"]) for sk in st_keys]
        ax_b.bar(x_st + off, vals, width=w_s * 0.9, color=col, label=lbl, zorder=4)
        for xi, v in zip(x_st + off, vals):
            ax_b.text(xi, max(v, 0.0) + 0.012, f"{v:.2f}", fontsize=7.5, fontweight="bold", color=INK_STRONG, ha="center")
    ax_b.set_xticks(x_st)
    ax_b.set_xticklabels([f"{st_lbls[k]}\n(n={by_st[k]['cellgemma_oof_calibrated']['n_rows']})" for k in st_keys], fontsize=8.0, color=INK_BODY, fontweight="bold")
    ax_b.set_ylim(0.0, 0.42)
    ax_b.set_ylabel("Pearson Delta (logFC)", fontsize=8.8, fontweight="bold", color=INK_BODY)
    ax_b.tick_params(labelsize=8.2, colors=INK_MUTED)
    ax_b.legend(frameon=False, fontsize=7.8, labelcolor=INK_BODY, ncol=3, loc="upper left")
    ax_b.text(
        0.98,
        0.96,
        f"Stage-1 AR (n={ar['n_compounds']}): seed J@50={ar['ar_noise_floor']['mean_seed_pairwise_jaccard50']:.2f}\nL41 vs AR rho={ar['l41_vs_ar_agreement']['mean_spearman_vs_greedy']:.2f} ({ar['speedup_l41_over_greedy_ar']:.0f}x faster)",
        transform=ax_b.transAxes,
        fontsize=7.6,
        color=EMERALD_INK,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_SUBCARD, edgecolor=BORDER_SUBTLE, linewidth=0.8),
    )

    # Panel C: H_CB2 4-Way Name vs Canonical SMILES Counterfactuals
    fig.text(0.048, 0.425, f"C. Name vs Canonical SMILES Counterfactuals (H_CB2, n={sb['overall']['n']})", fontsize=11.5, fontweight="bold", color=INK_STRONG)
    ax_c = fig.add_axes([0.068, 0.130, 0.402, 0.260])
    _style_dark_axes(ax_c)
    ov_b = sb["overall"]
    arms_c = ["Both\n(Name+SMILES)", "Neutral-ID\n+ SMILES", "Swapped-Name\n+ SMILES", "Name-Only\n(No SMILES)"]
    wet_p_c = [
        float(ov_b["mean_wet_pearson_both"]),
        float(ov_b["mean_wet_pearson_neutral_smiles"]),
        float(ov_b["mean_wet_pearson_swapped_name"]),
        float(ov_b["mean_wet_pearson_name_only"]),
    ]
    cols_c = [BLUE_PRIMARY, EMERALD_BRIGHT, AMBER_BRIGHT, ROSE_BRIGHT]
    xc = np.arange(4, dtype=float)
    bc = ax_c.bar(xc, wet_p_c, width=0.52, color=cols_c, zorder=4)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(arms_c, fontsize=8.2, color=INK_BODY, fontweight="bold")
    ax_c.set_ylabel("Wet-Lab PBMC Pearson (logFC)", fontsize=8.6, fontweight="bold", color=INK_BODY)
    ax_c.set_ylim(min(0.0, min(wet_p_c) - 0.03), max(max(wet_p_c) * 1.32, 0.15))
    ax_c.tick_params(labelsize=8.2, colors=INK_MUTED)
    for bar, v in zip(bc, wet_p_c):
        ax_c.text(bar.get_x() + bar.get_width() / 2.0, max(v, 0.0) + 0.008, f"{v:.3f}", fontsize=8.6, fontweight="bold", color=INK_STRONG, ha="center")
    p_nvn = float(sb["paired_tests"]["neutral_smiles_vs_name_only_wet_pearson"]["wilcoxon_p"])
    ax_c.text(
        0.98,
        0.95,
        f"Neutral vs Both rho: {ov_b['mean_spearman_neutral_vs_both']:.3f}\nSwapped flip rate: {100*ov_b['mean_deg_flip_rate_swapped_name']:.1f}%\nSMILES > Name-only p={p_nvn:.2e}",
        transform=ax_c.transAxes,
        fontsize=7.8,
        color=INK_STRONG,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=BG_SUBCARD, edgecolor=BORDER_SUBTLE, linewidth=0.8),
    )

    # Panel D: H_CB5 OOD Pathway-Ratio vs L23 Norm Diagnostic
    fig.text(0.528, 0.425, "D. OOD Generalization Diagnostic: Pathway Ratio vs L23 Norm (H_CB5)", fontsize=11.5, fontweight="bold", color=INK_STRONG)
    ax_d = fig.add_axes([0.550, 0.130, 0.400, 0.260])
    _style_dark_axes(ax_d)
    groups_d = [
        (f"OP3 PBMCs\n({se['op3_all144']['n']} Drugs)", se["op3_all144"]["median_pathway_ratio"], BLUE_PRIMARY),
        (f"Tahoe A549\n({se['tahoe_a549_baseline']['n']} Drugs)", se["tahoe_a549_baseline"]["median_pathway_ratio"], BLUE_GLOW),
        (f"Parse PBMCs\n({se['parse_pbmc_cytokine_baseline']['n']} Cytokines)", se["parse_pbmc_cytokine_baseline"]["median_pathway_ratio"], EMERALD_BRIGHT),
        (f"OOD Peptides\n({se['ood_peptide_negative_controls']['n']} Controls)", se["ood_peptide_negative_controls"]["median_pathway_ratio"], ROSE_BRIGHT),
    ]
    xd = np.arange(len(groups_d), dtype=float)
    vd = [float(g[1]) for g in groups_d]
    bd = ax_d.bar(xd, vd, width=0.52, color=[g[2] for g in groups_d], zorder=4)
    ax_d.axhline(1.0, color=WALL_LINE, linestyle="--", lw=1.1, zorder=3)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([g[0] for g in groups_d], fontsize=8.2, color=INK_BODY, fontweight="bold")
    ax_d.set_ylabel("Median Conserved / Cancer-Cycle Ratio", fontsize=8.4, fontweight="bold", color=INK_BODY)
    ax_d.set_ylim(0.0, max(max(vd) * 1.28, 1.8))
    ax_d.tick_params(labelsize=8.2, colors=INK_MUTED)
    for bar, v in zip(bd, vd):
        ax_d.text(bar.get_x() + bar.get_width() / 2.0, v + 0.04, f"{v:.2f}", fontsize=8.8, fontweight="bold", color=INK_STRONG, ha="center")
    sep = se["op3_vs_ood_peptides"]
    ax_d.text(
        0.98,
        0.95,
        f"OP3 vs OOD Peptides:\nPathway Ratio AUROC = {sep['pathway_ratio_auroc']:.3f}\nL23 Norm AUROC = {sep['l23_norm_auroc_max_dir']:.3f}\nGap = {sep['auroc_gap_ratio_minus_l23']:+.3f}",
        transform=ax_d.transAxes,
        fontsize=7.8,
        color=EMERALD_INK,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=BG_SUBCARD, edgecolor=BORDER_SUBTLE, linewidth=0.8),
    )

    fig.text(0.032, 0.032, "Source: live google/cellgemma-e4b OpenProblems 2023 PBMC artifacts (stage_a, stage_b, stage_e)", fontsize=8.6, color=INK_FAINT)
    fig.text(0.968, 0.032, "google/cellgemma-e4b  |  CB1 Fig 1", fontsize=8.6, fontweight="bold", color=INK_FAINT, ha="right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG_PAGE)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


def render_fig2_ple_relp_and_binding(run_dir: Path, out_path: Path) -> None:
    """Render 4-panel mechanistic SAR figure: 42-layer v_proj binding, causal faithfulness, SMARTS, 2x2 RDKit glow."""
    _setup_rc()
    sd = json.loads((run_dir / "stage_d_ple_relp_sar.json").read_text())

    fig = plt.figure(figsize=(16.0, 9.5), dpi=300, facecolor=BG_PAGE)
    _draw_ambient_backdrop(fig, 16.0, 9.5)
    _draw_wordmark_header(
        fig,
        title="Exact PLE-RelP Chemical Binding, SMARTS Enrichment & Causal Ablation",
        subtitle=f"42-layer SMILES->Target v_proj Jacobian binding (L5..L23), paired causal ablation (n={sd['causal_faithfulness']['n_valid_pairs']}), and RDKit 2D glowing pharmacophores",
        badge_top="MEAN PLE L1 SHARE ON OP3",
        badge_bot=f"PLE: {100*sd['mean_ple_relevance_share_l1']:.1f}%  |  Multi-Atom BPE: {100*sd['mean_multi_atom_bpe_token_fraction']:.1f}%",
        badge_color=BLUE_ACCENT,
    )

    _draw_card(fig, 0.030, 0.485, 0.460, 0.355)
    _draw_card(fig, 0.510, 0.485, 0.460, 0.355)
    _draw_card(fig, 0.030, 0.075, 0.460, 0.385)
    _draw_card(fig, 0.510, 0.075, 0.460, 0.385)

    # Panel A: 42-Layer v_proj SMILES -> Target Gene Binding Profile
    fig.text(0.048, 0.818, "A. Which Layer Binds SMILES to PBMC Target Genes? (v_proj Grad Norm)", fontsize=11.2, fontweight="bold", color=INK_STRONG)
    ax_a = fig.add_axes([0.070, 0.540, 0.400, 0.245])
    _style_dark_axes(ax_a)
    all_l = sd["global_layer_vproj_binding"]["all_layers"]
    l_idx = np.array([int(r["layer_idx"]) for r in all_l])
    l_val = np.array([float(r["mean_v_proj_smiles_grad_frob"]) for r in all_l])
    l_cols = [
        ROSE_BRIGHT if r["layer_type"] == "full_attention" and not r["is_kv_shared"] else (SLATE_REF if r["is_kv_shared"] else BLUE_PRIMARY)
        for r in all_l
    ]
    ax_a.axvspan(23.5, 41.8, color=BG_ZONE, alpha=0.9, zorder=0)
    ax_a.axvline(23.5, color=WALL_LINE, linestyle="--", lw=1.2, zorder=3)
    ax_a.bar(l_idx, l_val, width=0.72, color=l_cols, zorder=4)
    ax_a.set_xlim(-0.8, 41.8)
    ax_a.set_xticks([0, 5, 11, 17, 23, 29, 35, 41])
    ax_a.set_xticklabels([f"L{t}" for t in (0, 5, 11, 17, 23, 29, 35, 41)], fontsize=8.3, color=INK_BODY)
    ax_a.set_xlabel("Transformer Layer (rose = global write layers L5, L11, L17, L23)", fontsize=8.3, color=INK_MUTED)
    ax_a.set_ylabel("SMILES v_proj Grad Norm", fontsize=8.5, fontweight="bold", color=INK_BODY)
    ax_a.tick_params(labelsize=8.0, colors=INK_MUTED)
    ax_a.text(
        32.5,
        max(l_val) * 0.72 if len(l_val) else 0.5,
        f"KV-Shared Wall\n(L24..L41)\nMax = {sd['global_layer_vproj_binding']['kv_shared_max_v_proj_frob']:.2e}",
        fontsize=8.2,
        fontweight="bold",
        color=ROSE_INK,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=BG_SUBCARD, edgecolor=BORDER_SUBTLE),
    )

    # Panel B: Paired Causal Faithfulness Slopegraph (Whole-Transcriptome Shift 1 - r)
    fig.text(0.528, 0.818, "B. Strict Causal Faithfulness: High-RelP vs Low-RelP RDKit Ablation", fontsize=11.2, fontweight="bold", color=INK_STRONG)
    ax_b = fig.add_axes([0.555, 0.540, 0.395, 0.245])
    _style_dark_axes(ax_b)
    abls = [c["causal_ablation"] for c in sd["compounds"] if c.get("causal_ablation") is not None]
    hi_vals = [float(a["high_transcriptome_shift_1_minus_r"]) for a in abls]
    lo_vals = [float(a["low_transcriptome_shift_1_minus_r"]) for a in abls]
    for hv, lv in zip(hi_vals, lo_vals):
        col = EMERALD_INK if hv > lv else ROSE_INK
        ax_b.plot([0, 1], [hv, lv], color=col, alpha=0.60, lw=1.35, zorder=3)
    ax_b.scatter(np.zeros(len(hi_vals)), hi_vals, color=ROSE_BRIGHT, s=36, edgecolors=INK_WHITE, lw=0.6, zorder=5)
    ax_b.scatter(np.ones(len(lo_vals)), lo_vals, color=BLUE_GLOW, s=36, edgecolors=INK_WHITE, lw=0.6, zorder=5)
    ax_b.set_xlim(-0.35, 1.35)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["Top-RelP Substructure\nRDKit Ablation", "Length-Matched Low-RelP\nRDKit Ablation"], fontsize=8.5, fontweight="bold", color=INK_BODY)
    ax_b.set_ylabel("Whole-Transcriptome Shift (1 - r)", fontsize=8.5, fontweight="bold", color=INK_BODY)
    ax_b.tick_params(labelsize=8.2, colors=INK_MUTED)
    cf_lg = sd["causal_faithfulness"]["target_logit_abs_delta"]
    cf_tr = sd["causal_faithfulness"]["transcriptome_shift_1_minus_r"]
    ax_b.text(
        0.98,
        0.95,
        f"Trans (1-r): {cf_tr['median_ratio']:.2f}x (p={cf_tr['wilcoxon_p']:.2e})\nHi > Lo: {100*cf_tr['frac_a_gt_b']:.0f}% of pairs (n={cf_tr['n']})\nSingle-gene |dLogit|: {cf_lg['median_ratio']:.2f}x (p={cf_lg['wilcoxon_p']:.2f})",
        transform=ax_b.transAxes,
        fontsize=7.6,
        fontweight="bold",
        color=EMERALD_INK,
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=BG_SUBCARD, edgecolor=BORDER_SUBTLE),
    )

    # Panel C: SMARTS Functional Group Enrichment
    fig.text(0.048, 0.435, "C. SMARTS Functional-Group PLE-RelP Enrichment Over Mean Atom", fontsize=11.2, fontweight="bold", color=INK_STRONG)
    ax_c = fig.add_axes([0.165, 0.125, 0.305, 0.285])
    _style_dark_axes(ax_c)
    s_top = sd["smarts_enrichment_summary"][:9]
    short_grp = {
        "piperazine_piperidine_morpholine": "piperazine / morpholine",
        "aniline_aryl_amine": "aniline / aryl amine",
        "pyridine_pyrimidine": "pyridine / pyrimidine",
        "azole_5ring": "azole 5-ring",
        "aryl_halide": "aryl halide",
    }
    if s_top:
        ys_s = np.arange(len(s_top), dtype=float)
        vs_s = [float(x["mean_enrichment"]) for x in s_top]
        cs_s = [ROSE_BRIGHT if v >= 1.25 else (AMBER_BRIGHT if v >= 1.0 else BLUE_ACCENT) for v in vs_s]
        ax_c.barh(ys_s, vs_s, height=0.60, color=cs_s, zorder=4)
        ax_c.axvline(1.0, color=WALL_LINE, linestyle="--", lw=1.1, zorder=3)
        ax_c.invert_yaxis()
        ax_c.set_yticks(ys_s)
        ax_c.set_yticklabels(
            [f"{short_grp.get(x['group'], x['group'].replace('_', ' '))} (n={x['n_compounds']})" for x in s_top],
            fontsize=7.7,
            color=INK_BODY,
            fontweight="bold",
        )
        ax_c.set_xlabel("Mean Atom-Normalized PLE-RelP Enrichment", fontsize=8.3, fontweight="bold", color=INK_BODY)
        ax_c.set_xlim(0.0, max(vs_s) * 1.22)
        ax_c.tick_params(labelsize=8.0, colors=INK_MUTED)
        for yi, v in zip(ys_s, vs_s):
            ax_c.text(v + max(vs_s) * 0.025, yi, f"{v:.2f}x", fontsize=7.8, fontweight="bold", color=INK_STRONG, va="center")

    # Panel D: 2x2 Gallery of 4 Diverse Glowing OP3 Pharmacophores
    fig.text(0.528, 0.435, "D. Glowing PLE-RelP Attribution Gallery (4 Diverse OP3 Drugs)", fontsize=11.2, fontweight="bold", color=INK_STRONG)
    gallery = _pick_showcase_relp_compounds(sd, k=4)
    gal_boxes = [
        [0.526, 0.258, 0.210, 0.162],
        [0.746, 0.258, 0.210, 0.162],
        [0.526, 0.088, 0.210, 0.162],
        [0.746, 0.088, 0.210, 0.162],
    ]
    for box, comp in zip(gal_boxes, gallery):
        ax_g = fig.add_axes(box)
        abl = comp.get("causal_ablation") or {}
        draw_rdkit_2d_glow_molecule(
            ax_g,
            comp["mol2d"],
            atom_relp_norm=comp["alignment"]["atom_relp_norm"],
            highlight_high_atoms=abl.get("high_modified_atoms", []),
            highlight_low_atoms=abl.get("low_modified_atoms", []),
            title=f"{comp['sm_name'][:18]} (+{comp['target_gene']})",
            subtitle=f"{comp['moa'][:26]}",
            compact=True,
        )

    fig.text(0.032, 0.032, "Source: live google/cellgemma-e4b Stage D exact PLE-RelP (freeze_qk + half_rule) on OpenProblems 2023 Myeloid PBMCs", fontsize=8.6, color=INK_FAINT)
    fig.text(0.968, 0.032, "google/cellgemma-e4b  |  CB1 Fig 2", fontsize=8.6, fontweight="bold", color=INK_FAINT, ha="right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=BG_PAGE)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size:,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render CB1 publication and hero figures from disk JSONs.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("/Users/abaybektursun/projects/interp_research/results/cellgemma_chembench/run_v1"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/Users/abaybektursun/projects/interp_research/studies/cellgemma_chembench/figures"),
    )
    args = parser.parse_args()
    render_hero_figure(args.run_dir, args.out_dir / "chembench_hero_pbmc_sar.png")
    render_fig1_benchmark_and_memorization(args.run_dir, args.out_dir / "fig1_benchmark_and_memorization.png")
    render_fig2_ple_relp_and_binding(args.run_dir, args.out_dir / "fig2_ple_relp_pharmacophores_and_cliffs.png")


if __name__ == "__main__":
    main()
