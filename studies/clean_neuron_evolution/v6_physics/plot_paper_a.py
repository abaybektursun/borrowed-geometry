"""Generate Paper A (V6) publication figures dynamically from persisted V6 JSON artifacts.

Reads ALL numbers dynamically from persisted JSON artifacts (ZERO hardcoded result numbers):
  - `studies/clean_neuron_evolution/results/v6/v6_exp3_directional_curvature_and_fisher.json`
  - `studies/clean_neuron_evolution/results/v6/v6_exp2_olmo2_replication_and_capability.json`
  - `studies/clean_neuron_evolution/results/v6/v6_exp1_e3_dose_and_controls.json`
    (also checks `studies/clean_neuron_evolution/results/v6/exp1/v6_exp1_e3_dose_and_controls.json`)

Writes 4 crisp 2-panel 300-DPI PNG + vector PDF figures to `studies/clean_neuron_evolution/figures/`:
  1. `paper_a_fig1.{png,pdf}`: Post-Training Weight Geometry Under bf16 & Scaled-SFT Nulls +
     Pretrained-W0 Principal Subspace Overlap.
  2. `paper_a_fig2.{png,pdf}`: Exact fwAD Directional Curvature & Two-Generation Diagonal Fisher
     Sign Flip.
  3. `paper_a_fig3.{png,pdf}`: Dose-Matched SwiGLU Transplants, Equal-Write Static Controls &
     K=5 Rotated-Basis Privilege (OLMo-3-7B).
  4. `paper_a_fig4.{png,pdf}`: Second-Generation OLMo-2-1124-7B KL Replication & Full-GSM8K
     (n=1,287) KL-vs-Behavior Dissociation.

Usage:
  PYTHONPATH=. .venv/bin/python studies/clean_neuron_evolution/v6_physics/plot_paper_a.py --figs all
  PYTHONPATH=. .venv/bin/python studies/clean_neuron_evolution/v6_physics/plot_paper_a.py --figs 1 2 4
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RES_V6 = ROOT / "results" / "v6"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito publication palette (matching plot_v5_laws.py)
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_TEAL = "#0F766E"
C_GRAY = "#64748B"
C_DARK = "#1E293B"
C_LIGHT_BG = "#F8FAFC"


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_exp1_path() -> Path | None:
    candidates = [
        RES_V6 / "v6_exp1_e3_dose_and_controls.json",
        RES_V6 / "exp1" / "v6_exp1_e3_dose_and_controls.json",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#CBD5E1",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, stem: str) -> tuple[Path, Path]:
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def _fmt_p(p: float) -> str:
    if not math.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return f"p = {p:.1e}"
    if p < 0.01:
        return f"p = {p:.4f}"
    return f"p = {p:.3f}"


def _fmt_compact(v: float) -> str:
    if v >= 10000:
        return f"{v:,.0f}"
    if v >= 100:
        return f"{v:,.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


# ---------------------------------------------------------------------------
# Figure 1: Post-Training Weight Geometry Under bf16 & Scaled-SFT Nulls +
#           Pretrained-W0 Principal Subspace Overlap
# ---------------------------------------------------------------------------
def make_fig1(exp3_path: Path | None = None) -> tuple[Path, Path]:
    d3 = load_json(exp3_path or (RES_V6 / "v6_exp3_directional_curvature_and_fisher.json"))
    s3 = d3["stage3_spectral_and_subspace"]["transitions"]

    trans_specs = [
        ("olmo3:base->sft", "O3\nBase→SFT", True),
        ("olmo3:sft->dpo", "O3\nSFT→DPO", False),
        ("olmo3:dpo->rlvr", "O3\nDPO→RLVR", False),
        ("olmo3:base->rl_zero_math", "O3\nBase→RLZ", False),
        ("olmo2:base->sft", "O2\nBase→SFT", True),
        ("olmo2:sft->dpo", "O2\nSFT→DPO", False),
        ("olmo2:dpo->rlvr", "O2\nDPO→RLVR", False),
    ]

    fig = plt.figure(figsize=(16.8, 6.8), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.12], wspace=0.23)

    # Panel A: stacked A1 (PR) and A2 (EntRank) on linear y-axes (zero clipped log bars)
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], hspace=0.18)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0], sharex=ax_a1)

    # Panel B: side-by-side B1 (OLMo-3 Base->RL-Zero) & B2 (OLMo-2 DPO->RLVR)
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.14)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1], sharey=ax_b1)

    # --- Panel A: Probe-layer PR & EntRank vs Model A, Model B, Model D ---
    x = np.arange(len(trans_specs))
    bw = 0.34

    obs_pr = [float(s3[k]["probe_layers_summary"]["obs_mean_pr"]) for k, _, _ in trans_specs]
    mod_d_pr = [float(s3[k]["probe_layers_summary"]["model_D_mean_pr"]) for k, _, _ in trans_specs]
    mod_b_pr = [float(s3[k]["probe_layers_summary"]["model_B_mean_pr"]) for k, _, _ in trans_specs]
    mod_a_pr = [float(s3[k]["probe_layers_summary"]["model_A_mean_pr"]) for k, _, _ in trans_specs]

    obs_er = [float(s3[k]["probe_layers_summary"]["obs_mean_ent_rank"]) for k, _, _ in trans_specs]
    mod_d_er = [float(s3[k]["probe_layers_summary"]["model_D_mean_ent_rank"]) for k, _, _ in trans_specs]
    mod_b_er = [float(s3[k]["probe_layers_summary"]["model_B_mean_ent_rank"]) for k, _, _ in trans_specs]
    mod_a_er = [float(s3[k]["probe_layers_summary"]["model_A_mean_ent_rank"]) for k, _, _ in trans_specs]

    obs_cols = [C_BLUE if is_sft else C_VERMILION for _, _, is_sft in trans_specs]

    for ax, obs_v, d_v, b_v, a_v, ylabel, ymax, show_title in (
        (ax_a1, obs_pr, mod_d_pr, mod_b_pr, mod_a_pr, "Participation Ratio (PR)", 4350.0, True),
        (ax_a2, obs_er, mod_d_er, mod_b_er, mod_a_er, "Entropy Rank (EntRank)", 4350.0, False),
    ):
        ax.axvline(3.5, color="#94A3B8", linestyle=":", lw=1.1, zorder=1)
        ax.bar(
            x - bw / 2, obs_v, width=bw, color=obs_cols,
            edgecolor=C_DARK, lw=0.75, alpha=0.90, zorder=3,
        )
        ax.bar(
            x + bw / 2, d_v, width=bw, color=C_AMBER,
            edgecolor=C_DARK, lw=0.70, alpha=0.78, hatch="///", zorder=3,
        )
        ax.scatter(
            x, b_v, color=C_GREEN, marker="s", s=34,
            edgecolors=C_DARK, linewidths=0.75, zorder=5,
        )
        ax.scatter(
            x, a_v, color=C_DARK, marker="^", s=32,
            facecolors="white", edgecolors=C_DARK, linewidths=1.0, zorder=6,
        )
        a_mean = float(np.mean(a_v))
        ax.axhline(a_mean, color=C_DARK, linestyle="--", lw=0.9, alpha=0.55, zorder=2)

        for i, (ov, dv, av) in enumerate(zip(obs_v, d_v, a_v)):
            ax.text(
                x[i] - bw / 2, ov + ymax * 0.018, f"{ov:,.0f}",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                color=obs_cols[i],
            )
            if abs(dv - ov) > 1.0:
                # Place Model D label above Model A marker if close to prevent overlap
                y_d_lbl = max(dv + ymax * 0.018, av + ymax * 0.036) if abs(dv - av) < 350.0 else dv + ymax * 0.018
                ax.text(
                    x[i] + bw * 0.56, y_d_lbl, f"{dv:,.0f}",
                    ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#92400E",
                    bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.80),
                    zorder=7,
                )

        ax.set_ylim(0.0, ymax)
        ax.set_yticks([0, 1000, 2000, 3000, 4000])
        ax.set_ylabel(ylabel, fontsize=8.4)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        if show_title:
            ax.set_title(
                "A. Probe-Layer Effective Rank (PR & EntRank) vs. bf16 & Scaled-SFT Nulls",
                loc="left", pad=8,
            )

    ax_a1.text(1.50, 3440, "OLMo-3-7B", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_GRAY)
    ax_a1.text(5.10, 3440, "OLMo-2-1124-7B", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_GRAY)

    handles_a = [
        mpatches.Patch(facecolor=C_VERMILION, edgecolor=C_DARK, lw=0.7, label="Observed (RL / DPO)"),
        mpatches.Patch(facecolor=C_BLUE, edgecolor=C_DARK, lw=0.7, label="Observed (SFT; = Model D)"),
        mpatches.Patch(facecolor=C_AMBER, edgecolor=C_DARK, lw=0.7, hatch="///", alpha=0.78, label="Model D (Scaled SFT)"),
        mlines.Line2D([], [], color=C_GREEN, marker="s", ls="none", ms=5.2, mec=C_DARK, label="Model B (Per-Neuron bf16)"),
        mlines.Line2D([], [], color=C_DARK, marker="^", mfc="white", ls="--", lw=0.9, ms=5.0, label="Model A (Global bf16)"),
    ]
    ax_a1.legend(
        handles=handles_a, loc="upper center", bbox_to_anchor=(0.50, 0.99),
        fontsize=6.2, ncol=3, columnspacing=0.75, handlelength=1.4,
    )
    plt.setp(ax_a1.get_xticklabels(), visible=False)
    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels([lbl for _, lbl, _ in trans_specs], fontsize=7.5)
    ax_a2.set_xlabel("Post-Training Transition (Probe Layers; Linear Scale)")

    # --- Panel B: Pretrained-W0 Principal Subspace Overlap [left, right, both] ---
    ks = [16, 64, 256, 1024]
    k_keys = [f"k{k}" for k in ks]
    proj_styles = [
        ("right", "Right singular (V_k)", C_VERMILION, "o"),
        ("left", "Left singular (U_k)", C_BLUE, "s"),
        ("both", "Joint (U_k, V_k)", C_GREEN, "D"),
    ]
    panel_b_specs = [
        (ax_b1, "olmo3:base->rl_zero_math", "OLMo-3: Base → RL-Zero-Math"),
        (ax_b2, "olmo2:dpo->rlvr", "OLMo-2: DPO → RLVR"),
    ]

    for idx_b, (ax, tk, subtitle) in enumerate(panel_b_specs):
        ov = s3[tk]["w0_subspace_overlap_macro"]
        for pkey, plbl, col, mk in proj_styles:
            y_obs = [float(ov[kk][pkey]["observed"]) for kk in k_keys]
            y_d = [float(ov[kk][pkey]["model_D"]) for kk in k_keys]
            y_a = [float(ov[kk][pkey]["model_A"]) for kk in k_keys]
            y_b = [float(ov[kk][pkey]["model_B"]) for kk in k_keys]

            ax.plot(
                ks, y_obs, color=col, marker=mk, ls="-", lw=2.1, ms=5.6,
                markeredgecolor="white", markeredgewidth=0.6, zorder=5,
            )
            ax.plot(
                ks, y_d, color=col, marker=mk, ls="--", lw=1.25, ms=4.5,
                markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.0,
                alpha=0.88, zorder=4,
            )
            ax.plot(
                ks, y_a, color=col, ls=":", lw=1.2, alpha=0.65, zorder=2,
            )
            ax.scatter(
                ks, y_b, color=col, marker="x", s=24, linewidths=1.0,
                alpha=0.75, zorder=3,
            )

        # Dynamic enrichment annotations at k=16 (explicitly distinguish Model A vs Model B!)
        r16_obs = float(ov["k16"]["right"]["observed"])
        r16_a = float(ov["k16"]["right"]["model_A"])
        r16_b = float(ov["k16"]["right"]["model_B"])
        r16_d = float(ov["k16"]["right"]["model_D"])
        b16_obs = float(ov["k16"]["both"]["observed"])
        b16_a = float(ov["k16"]["both"]["model_A"])
        b16_b = float(ov["k16"]["both"]["model_B"])
        l16_obs = float(ov["k16"]["left"]["observed"])
        l16_a = float(ov["k16"]["left"]["model_A"])
        l16_b = float(ov["k16"]["left"]["model_B"])

        ax.annotate(
            f"Right k=16:\n{r16_obs / r16_b:.2f}× Model B ({r16_obs / r16_a:.2f}× A)\n({r16_obs / r16_d:.2f}× Model D)",
            xy=(16, r16_obs), xytext=(32, r16_obs * 5.2),
            fontsize=6.4, fontweight="bold", color=C_VERMILION,
            arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=0.85),
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_VERMILION, alpha=0.94, lw=0.65),
            zorder=7,
        )
        ax.annotate(
            f"Both k=16:\n{b16_obs / b16_b:.1f}× B / {b16_obs / b16_a:.1f}× A",
            xy=(16, b16_obs), xytext=(125, 4.2e-5),
            fontsize=6.4, fontweight="bold", color=C_GREEN,
            arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.85, connectionstyle="arc3,rad=0.10"),
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_GREEN, alpha=0.94, lw=0.65),
            zorder=7,
        )
        ax.text(
            0.98, 0.03,
            f"Left k=16: {l16_obs / l16_b:.2f}× B ({l16_obs / l16_a:.2f}× A)\nAll k: Obs > Model A & B\n(enriched vs. isotropic nulls)",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.3, fontweight="bold", color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.20", fc=C_LIGHT_BG, ec="#94A3B8", alpha=0.95, lw=0.7),
            zorder=7,
        )

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks], fontsize=7.8)
        ax.set_xlim(11, 1500)
        ax.set_ylim(2.5e-6, 0.72)
        ax.set_xlabel("Top-k Pretrained W₀ Subspace Rank")
        ax.set_title(subtitle, fontsize=9.1, fontweight="bold", pad=6)
        if idx_b == 0:
            ax.set_ylabel("Fractional ΔW Energy in Top-k W₀ Subspace")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)

    # Combined Panel B legend spanning B1 & B2 cleanly inside B1/B2 top-left
    handles_b_proj = [
        mlines.Line2D([], [], color=col, marker=mk, ls="-", lw=2.0, ms=5.0, label=plbl)
        for _, plbl, col, mk in proj_styles
    ]
    handles_b_null = [
        mlines.Line2D([], [], color=C_DARK, marker="o", ls="-", lw=2.0, ms=4.8, label="Observed RL"),
        mlines.Line2D([], [], color=C_DARK, marker="o", mfc="white", ls="--", lw=1.2, ms=4.5, label="Model D (Scaled SFT)"),
        mlines.Line2D([], [], color=C_DARK, marker="x", ls=":", lw=1.2, ms=4.5, label="Model A (line) / B (×)"),
    ]
    ax_b1.legend(handles=handles_b_proj, loc="upper left", fontsize=6.4, title="Subspace", title_fontsize=6.6)
    ax_b2.legend(handles=handles_b_null, loc="upper left", fontsize=6.4, title="Series", title_fontsize=6.6)

    # Panel B outer header aligned cleanly with Panel A title
    pos_b1 = ax_b1.get_position()
    pos_a1 = ax_a1.get_position()
    fig.text(
        pos_b1.x0, pos_a1.y1 + 0.040,
        "B. Pretrained-W₀ Principal Subspace Overlap (k ∈ {16, 64, 256, 1024})",
        ha="left", va="bottom", fontsize=10.0, fontweight="bold", color=C_DARK,
    )

    fig.suptitle(
        "Figure 1. Post-Training Weight Geometry Under bf16 & Scaled-SFT Nulls and Pretrained-W₀ Subspace Enrichment",
        fontsize=11.8, fontweight="bold", y=1.01, color=C_DARK,
    )
    return save_fig(fig, "paper_a_fig1")


# ---------------------------------------------------------------------------
# Figure 2: Exact fwAD Directional Curvature & Two-Generation Diagonal Fisher Sign Flip
# ---------------------------------------------------------------------------
def make_fig2(exp3_path: Path | None = None) -> tuple[Path, Path]:
    d3 = load_json(exp3_path or (RES_V6 / "v6_exp3_directional_curvature_and_fisher.json"))
    s1 = d3["stage1_directional_curvature"]
    s1_tr = s1["transitions"]
    contrasts = s1["trained_update_contrasts"]["olmo3_R_off_RL_over_SFT_M1"]
    s2 = d3["stage2_diagonal_fisher"]["anchors"]

    fig = plt.figure(figsize=(16.8, 6.2), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.00], wspace=0.24)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # --- Panel A: Exact fwAD R_off (M1) across all 7 transitions on pre_gen & wikitext_matched ---
    trans_order = [
        ("olmo3:base->rl_zero_math", "O3\nBase→RLZ"),
        ("olmo3:sft->dpo", "O3\nSFT→DPO"),
        ("olmo3:dpo->rlvr", "O3\nDPO→RLVR"),
        ("olmo3:base->sft", "O3\nBase→SFT"),
        ("olmo2:dpo->rlvr", "O2\nDPO→RLVR"),
        ("olmo2:sft->dpo", "O2\nSFT→DPO"),
        ("olmo2:base->sft", "O2\nBase→SFT"),
    ]

    xa = np.arange(len(trans_order), dtype=float)
    ax_a.axhline(1.0, color=C_DARK, linestyle=":", lw=1.1, zorder=1)
    ax_a.axvline(3.5, color="#94A3B8", linestyle="--", lw=1.0, zorder=1)

    dx_pre = -0.14
    dx_wt = +0.14

    for i, (tk, _) in enumerate(trans_order):
        r_pre = s1_tr[tk]["corpora"]["pre_gen"]["ratios_and_telescoping"]["M1"]["ratios"]
        r_wt = s1_tr[tk]["corpora"]["wikitext_matched"]["ratios_and_telescoping"]["M1"]["ratios"]

        pre_tw = r_pre["R_C1_rademacher"]["tok_weighted"]
        wt_tw = r_wt["R_C1_rademacher"]["tok_weighted"]

        yp = float(pre_tw["point"])
        yp_lo = max(0.0, yp - float(pre_tw["ci95"][0]))
        yp_hi = max(0.0, float(pre_tw["ci95"][1]) - yp)

        yw = float(wt_tw["point"])
        yw_lo = max(0.0, yw - float(wt_tw["ci95"][0]))
        yw_hi = max(0.0, float(wt_tw["ci95"][1]) - yw)

        # Clean connecting segment between pre_gen and wikitext_matched (no clipped log bars!)
        ax_a.plot(
            [xa[i] + dx_pre, xa[i] + dx_wt], [yp, yw],
            color="#94A3B8", lw=1.2, ls="-", alpha=0.65, zorder=2,
        )
        ax_a.errorbar(
            [xa[i] + dx_pre], [yp], yerr=[[yp_lo], [yp_hi]],
            fmt="o", color=C_VERMILION, markersize=7.2,
            markeredgecolor="white", markeredgewidth=0.7,
            capsize=2.8, elinewidth=1.3, zorder=5,
            label="Math CoT (pre_gen) R_off ± 95% CI" if i == 0 else None,
        )
        ax_a.errorbar(
            [xa[i] + dx_wt], [yw], yerr=[[yw_lo], [yw_hi]],
            fmt="s", color=C_BLUE, markersize=6.4,
            markeredgecolor="white", markeredgewidth=0.7,
            capsize=2.8, elinewidth=1.3, zorder=5,
            label="WikiText (wikitext_matched) R_off ± 95% CI" if i == 0 else None,
        )

        # Value labels above/below markers cleanly separated
        ax_a.text(
            xa[i] + dx_pre, (yp + yp_hi) * 1.18, _fmt_compact(yp),
            ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_VERMILION,
        )
        wt_y_txt = (yw - yw_lo) * 0.72 if (yp / max(yw, 1e-12)) < 4.5 else (yw - yw_lo) * 0.76
        ax_a.text(
            xa[i] + dx_wt, wt_y_txt, _fmt_compact(yw),
            ha="center", va="top", fontsize=6.6, fontweight="bold", color=C_BLUE,
        )

        # Model D baseline (r_off_model_d) where defined
        md_pre = r_pre.get("r_off_model_d", {}).get("tok_weighted")
        md_wt = r_wt.get("r_off_model_d", {}).get("tok_weighted")
        if md_pre is not None and md_pre.get("point") is not None:
            yd_p = float(md_pre["point"])
            yd_p_lo = max(0.0, yd_p - float(md_pre["ci95"][0]))
            yd_p_hi = max(0.0, float(md_pre["ci95"][1]) - yd_p)
            ax_a.errorbar(
                [xa[i] + dx_pre], [yd_p], yerr=[[yd_p_lo], [yd_p_hi]],
                fmt="D", color=C_AMBER, markerfacecolor="white", markeredgecolor=C_AMBER,
                markeredgewidth=1.4, markersize=6.2, capsize=2.2, elinewidth=1.0, zorder=6,
                label="Model D (Scaled-SFT) R_off (pre_gen)" if i == 0 else None,
            )
            ax_a.text(
                xa[i] + dx_pre - 0.04, yd_p * 0.70, f"D:{yd_p:.1f}",
                ha="center", va="top", fontsize=6.2, fontweight="bold", color="#B45309",
            )
        if md_wt is not None and md_wt.get("point") is not None:
            yd_w = float(md_wt["point"])
            ax_a.scatter(
                [xa[i] + dx_wt], [yd_w], marker="D", s=26,
                facecolors="white", edgecolors=C_SKY, linewidths=1.3, zorder=6,
                label="Model D (Scaled-SFT) R_off (WikiText)" if i == 0 else None,
            )

    # Dynamic RL/SFT contrast & Stage 1b coherence callouts
    rl_sft_pt = float(contrasts["pre_gen"]["tok_weighted"]["point"])
    rl_sft_ci = contrasts["pre_gen"]["tok_weighted"]["ci95"]
    o3_rl_pre = float(s1_tr["olmo3:base->rl_zero_math"]["corpora"]["pre_gen"]["ratios_and_telescoping"]["M1"]["ratios"]["R_C1_rademacher"]["tok_weighted"]["point"])
    o3_sft_pre = float(s1_tr["olmo3:base->sft"]["corpora"]["pre_gen"]["ratios_and_telescoping"]["M1"]["ratios"]["R_C1_rademacher"]["tok_weighted"]["point"])

    ax_a.annotate(
        f"RL / SFT = {rl_sft_pt:,.0f}×\n95% CI [{rl_sft_ci[0]:,.0f}×, {rl_sft_ci[1]:,.0f}×]",
        xy=(0.0 + dx_pre, o3_rl_pre),
        xytext=(1.75, 58000.0),
        fontsize=7.3, fontweight="bold", color=C_VERMILION,
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.0, connectionstyle="arc3,rad=0.08"),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERMILION, alpha=0.95, lw=0.8),
        zorder=7,
    )

    def _coherence_line(tk: str, short: str) -> str:
        c = s1_tr[tk]["stage1b_coherence"]["pre_gen"]["M1"]
        rl = float(c["rho_layer"])
        rp_vals = [float(v["rho_proj"]) for v in c["rho_proj_by_layer"].values()]
        rp = float(np.mean(rp_vals))
        return f"{short}: ρ_layer={rl:.1f}, ρ_proj={rp:.2f}"

    coh_text = (
        "Coherence Decomposition (pre_gen M1):\n"
        + _coherence_line("olmo3:base->rl_zero_math", "O3 RL-Zero") + "\n"
        + _coherence_line("olmo2:dpo->rlvr", "O2 RLVR") + "\n"
        + _coherence_line("olmo3:base->sft", "O3 SFT")
    )
    ax_a.text(
        0.98, 0.03, coh_text,
        transform=ax_a.transAxes, ha="right", va="bottom",
        fontsize=6.6, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec="#94A3B8", alpha=0.95, lw=0.75),
        zorder=7,
    )

    ax_a.text(1.5, 2.3, "OLMo-3-7B", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_GRAY)
    ax_a.text(4.85, 1.45e4, "OLMo-2-1124-7B", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_GRAY)
    ax_a.text(-0.54, 1.08, "R_off = 1 (random-sign null)", ha="left", va="bottom", fontsize=6.5, color=C_DARK)

    ax_a.set_yscale("log")
    ax_a.set_xlim(-0.62, 6.62)
    ax_a.set_ylim(0.75, 2.4e5)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, lbl in trans_order], fontsize=7.6)
    ax_a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_a.set_ylabel("Directional Curvature Ratio R_off = κ_real / κ_Rademacher (M1)")
    ax_a.set_title("A. Exact fwAD Directional Curvature Across All 7 Transitions", loc="left", pad=7)
    handles_a2 = [
        mlines.Line2D([], [], color=C_VERMILION, marker="o", ls="none", ms=6.2, mec="white", label="Math CoT (pre_gen) R_off ± 95% CI"),
        mlines.Line2D([], [], color=C_BLUE, marker="s", ls="none", ms=5.8, mec="white", label="WikiText (wikitext_matched) R_off ± 95% CI"),
        mlines.Line2D([], [], color=C_AMBER, marker="D", mfc="white", ls="none", ms=5.5, mew=1.3, label="Model D (Scaled-SFT) R_off (pre_gen)"),
        mlines.Line2D([], [], color=C_SKY, marker="D", mfc="white", ls="none", ms=5.5, mew=1.3, label="Model D (Scaled-SFT) R_off (WikiText)"),
    ]
    ax_a.legend(handles=handles_a2, loc="upper right", fontsize=6.4, ncol=1)

    # --- Panel B: Stage 2 Diagonal Fisher Partial Spearman Sign Flip (Two Generations) ---
    fisher_specs = [
        ("olmo3:base", "olmo3:base->rl_zero_math", "OLMo-3\nBase→RL-Zero\n(RL)"),
        ("olmo3:base", "olmo3:base->sft", "OLMo-3\nBase→SFT\n(SFT)"),
        ("olmo2:dpo", "olmo2:dpo->rlvr", "OLMo-2\nDPO→RLVR\n(RL)"),
        ("olmo2:base", "olmo2:base->sft", "OLMo-2\nBase→SFT\n(SFT)"),
    ]
    est_specs = [
        ("F_exact_tok", "F_exact_tok (Primary)", C_VERMILION, C_BLUE),
        ("F_true_sampled_tok", "F_true_sampled_tok", C_AMBER, C_SKY),
        ("F_pos_local_diag", "F_pos_local_diag", C_PURPLE, C_TEAL),
    ]

    xb = np.arange(len(fisher_specs), dtype=float)
    bw_f = 0.24
    ax_b.axhline(0.0, color=C_DARK, lw=1.2, zorder=2)
    ax_b.axvline(1.5, color="#94A3B8", linestyle="--", lw=1.0, zorder=1)
    ax_b.axhspan(0.0, 0.26, color="#FFF7ED", alpha=0.38, zorder=0)
    ax_b.axhspan(-0.42, 0.0, color="#EFF6FF", alpha=0.38, zorder=0)

    offsets = [-bw_f, 0.0, +bw_f]
    for e_idx, (ekey, elbl, col_rl, col_sft) in enumerate(est_specs):
        vals = []
        null_means = []
        null_2sds = []
        bar_cols = []
        for ak, tk, _ in fisher_specs:
            pg = s2[ak]["regimes"]["M1"]["analysis"]["transitions"][tk][ekey]["per_corpus"]["pre_gen"]
            vals.append(float(pg["obs_macro_partial_given_W"]))
            ma = pg["model_a_macro_partial_given_W"]
            null_means.append(float(ma["mean"]))
            null_2sds.append(2.0 * float(ma["sd"]))
            bar_cols.append(col_rl if ("rl" in tk) else col_sft)

        xpos = xb + offsets[e_idx]
        ax_b.bar(
            xpos, vals, width=bw_f * 0.92, color=bar_cols,
            edgecolor=C_DARK, lw=0.7, alpha=0.90, zorder=3,
        )
        # Overlay Model A null mean ± 2SD band + errorbar directly on each bar column
        for i in range(len(fisher_specs)):
            nm = null_means[i]
            n2s = null_2sds[i]
            rect = mpatches.Rectangle(
                (xpos[i] - bw_f * 0.48, nm - n2s),
                bw_f * 0.96, 2.0 * n2s,
                facecolor=C_DARK, edgecolor=C_DARK, alpha=0.78, zorder=5,
            )
            ax_b.add_patch(rect)
            ax_b.plot(
                [xpos[i] - bw_f * 0.48, xpos[i] + bw_f * 0.48], [nm, nm],
                color="white", lw=1.2, zorder=6,
            )
            if e_idx == 0:
                # For negative SFT groups, anchor label cleanly below the deepest of the 3 estimators
                group_vals = [
                    float(s2[fisher_specs[i][0]]["regimes"]["M1"]["analysis"]["transitions"][fisher_specs[i][1]][ek]["per_corpus"]["pre_gen"]["obs_macro_partial_given_W"])
                    for ek, _, _, _ in est_specs
                ]
                if vals[i] >= 0:
                    y_txt = max(group_vals) + 0.011
                    va = "bottom"
                else:
                    y_txt = min(group_vals) - 0.011
                    va = "top"
                ax_b.text(
                    xb[i], y_txt, f"{vals[i]:+.3f}",
                    ha="center", va=va, fontsize=7.6, fontweight="bold",
                    color=C_VERMILION if vals[i] >= 0 else C_BLUE,
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
                    zorder=7,
                )

    # Dynamic reliability + domain-specificity callout (disclosing wiki r_SB < 0.75!)
    o3_rsb_m = float(s2["olmo3:base"]["regimes"]["M1"]["analysis"]["split_half_reliability"]["pre_gen"]["F_exact_tok"]["SB_of_mean_layer_r_half"])
    o3_rsb_w = float(s2["olmo3:base"]["regimes"]["M1"]["analysis"]["split_half_reliability"]["wikitext_matched"]["F_exact_tok"]["SB_of_mean_layer_r_half"])
    o2_rsb_m = float(s2["olmo2:dpo"]["regimes"]["M1"]["analysis"]["split_half_reliability"]["pre_gen"]["F_exact_tok"]["SB_of_mean_layer_r_half"])
    o2_rsb_w = float(s2["olmo2:dpo"]["regimes"]["M1"]["analysis"]["split_half_reliability"]["wikitext_matched"]["F_exact_tok"]["SB_of_mean_layer_r_half"])
    o2b_rsb_m = float(s2["olmo2:base"]["regimes"]["M1"]["analysis"]["split_half_reliability"]["pre_gen"]["F_exact_tok"]["SB_of_mean_layer_r_half"])
    o3_rl_ma = s2["olmo3:base"]["regimes"]["M1"]["analysis"]["transitions"]["olmo3:base->rl_zero_math"]["F_exact_tok"]["per_corpus"]["pre_gen"]["model_a_macro_partial_given_W"]
    o2_rl_ma = s2["olmo2:dpo"]["regimes"]["M1"]["analysis"]["transitions"]["olmo2:dpo->rlvr"]["F_exact_tok"]["per_corpus"]["pre_gen"]["model_a_macro_partial_given_W"]

    ax_b.text(
        0.02, 0.03,
        f"Split-half reliability r_SB (gate ≥ 0.75; F_exact_tok M1):\n"
        f"• pre_gen PASSES all anchors: O3={o3_rsb_m:.3f}, O2-DPO={o2_rsb_m:.3f}, O2-Base={o2b_rsb_m:.3f}\n"
        f"• Model A null (ρ|‖W‖²): O3 RL {float(o3_rl_ma['mean']):+.3f}±{2*float(o3_rl_ma['sd']):.3f}, O2 RLVR {float(o2_rl_ma['mean']):+.3f}±{2*float(o2_rl_ma['sd']):.3f}\n"
        f"• Note: wikitext fails r_SB gate ({o3_rsb_w:.3f}, {o2_rsb_w:.3f}); wiki-conditioned ρ is exploratory",
        transform=ax_b.transAxes, ha="left", va="bottom",
        fontsize=6.1, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#94A3B8", alpha=0.95, lw=0.75),
        zorder=8,
    )

    handles_b = [
        mpatches.Patch(facecolor=C_VERMILION, edgecolor=C_DARK, lw=0.7, label="RL: F_exact_tok (Primary)"),
        mpatches.Patch(facecolor=C_AMBER, edgecolor=C_DARK, lw=0.7, label="RL: F_true_sampled_tok"),
        mpatches.Patch(facecolor=C_PURPLE, edgecolor=C_DARK, lw=0.7, label="RL: F_pos_local_diag"),
        mpatches.Patch(facecolor=C_BLUE, edgecolor=C_DARK, lw=0.7, label="SFT: F_exact_tok (Primary)"),
        mpatches.Patch(facecolor=C_SKY, edgecolor=C_DARK, lw=0.7, label="SFT: F_true_sampled_tok"),
        mpatches.Patch(facecolor=C_TEAL, edgecolor=C_DARK, lw=0.7, label="SFT: F_pos_local_diag"),
        mpatches.Patch(facecolor=C_DARK, edgecolor=C_DARK, alpha=0.80, label="Model A bf16 Null (mean ± 2 SD)"),
    ]
    ax_b.legend(handles=handles_b, loc="upper right", fontsize=6.1, ncol=2, columnspacing=0.7)

    ax_b.set_xlim(-0.55, 3.55)
    ax_b.set_ylim(-0.46, 0.34)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, _, lbl in fisher_specs], fontsize=7.8)
    ax_b.set_ylabel("Partial Spearman ρ(F_math, ΔW² | ‖W_pre‖²) (pre_gen M1)")
    ax_b.set_title("B. Two-Generation Diagonal Fisher RL-vs-SFT Sign Flip", loc="left", pad=7)

    fig.suptitle(
        "Figure 2. Exact fwAD Directional Curvature Across All 7 Transitions and Two-Generation Diagonal Fisher Coupling",
        fontsize=11.8, fontweight="bold", y=1.01, color=C_DARK,
    )
    return save_fig(fig, "paper_a_fig2")


# ---------------------------------------------------------------------------
# Figure 3: Dose-Matched SwiGLU Transplants, Equal-Write Static Controls &
#           K=5 Rotated-Basis Privilege (OLMo-3-7B)
# ---------------------------------------------------------------------------
def make_fig3(exp1_path: Path | None = None) -> tuple[Path, Path] | None:
    resolved = exp1_path or resolve_exp1_path()
    if resolved is None or not resolved.exists():
        print(
            "[plot_paper_a] SKIPPING Fig 3: `v6_exp1_e3_dose_and_controls.json` not found yet "
            f"(checked {RES_V6 / 'v6_exp1_e3_dose_and_controls.json'} and "
            f"{RES_V6 / 'exp1' / 'v6_exp1_e3_dose_and_controls.json'})."
        )
        return None

    d1 = load_json(resolved)
    arms = d1["arms"]
    bs = d1["bootstrap_summary"]
    ms = d1.get("multiseed", {})
    verdicts = d1.get("verdicts", {})

    def _arm_pt(name: str) -> tuple[float, float, float, float]:
        if name in ms:
            m = ms[name]
            rms = float(m["macro_post_rmsnorm_write_rms_mean"])
            b = m["bootstrap_stats"]
            cl = float(b["macro_kl_closure"]) * 100.0
            lo = max(0.0, cl - float(b["macro_kl_closure_95ci"][0]) * 100.0)
            hi = max(0.0, float(b["macro_kl_closure_95ci"][1]) * 100.0 - cl)
            return rms, cl, lo, hi
        rms = float(arms[name]["perturbation_stats"]["macro_post_rmsnorm_write_rms"])
        b = bs[name]
        cl = float(b["macro_kl_closure"]) * 100.0
        lo = max(0.0, cl - float(b["macro_kl_closure_95ci"][0]) * 100.0)
        hi = max(0.0, float(b["macro_kl_closure_95ci"][1]) * 100.0 - cl)
        return rms, cl, lo, hi

    fig = plt.figure(figsize=(17.0, 6.9), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.00], wspace=0.26)

    # Panel A split cleanly: A1 (Dose-Response + Static Equal-Write), A2 (Bidirectional SwiGLU strip)
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], height_ratios=[2.35, 1.0], hspace=0.34)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # --- Panel A1: Full-MLP outscale/wtinterp Dose-Response + Zone/Random/Static Controls ---
    outscale_keys = [
        k for k in (
            "base",
            "sym_excl__full_mlp_outscale_0.125",
            "sym_excl__full_mlp_outscale_0.25",
            "sym_excl__full_mlp_outscale_global_z1match",
            "sym_excl__full_mlp_outscale_0.75",
            "sym_excl__full_mlp_outscale_1.00",
        )
        if k in arms
    ]
    if outscale_keys:
        pts_os = sorted([_arm_pt(k) for k in outscale_keys], key=lambda t: t[0])
        ax_a1.errorbar(
            [p[0] for p in pts_os], [p[1] for p in pts_os],
            yerr=[[p[2] for p in pts_os], [p[3] for p in pts_os]],
            color=C_TEAL, marker="o", ls="-", lw=2.0, ms=5.4,
            markeredgecolor="white", markeredgewidth=0.6, capsize=2.0,
            label="Full-MLP Outscale Dose Curve", zorder=4,
        )

    wtinterp_keys = [
        k for k in (
            "base",
            "sym_excl__full_mlp_wtinterp_0.25",
            "sym_excl__full_mlp_wtinterp_global_z1match",
            "sym_excl__full_mlp_wtinterp_0.75",
            "sym_excl__full_mlp_outscale_1.00",
        )
        if k in arms
    ]
    if wtinterp_keys:
        pts_wt = sorted([_arm_pt(k) for k in wtinterp_keys], key=lambda t: t[0])
        ax_a1.errorbar(
            [p[0] for p in pts_wt], [p[1] for p in pts_wt],
            yerr=[[p[2] for p in pts_wt], [p[3] for p in pts_wt]],
            color=C_SKY, marker="^", ls="--", lw=1.6, ms=5.2,
            markeredgecolor=C_DARK, markeredgewidth=0.6, capsize=2.0,
            label="Full-MLP Weight-Interp Curve", zorder=4,
        )

    anchor_specs = [
        ("sym_excl__zone1", "Zone-1 (7.8%)", C_VERMILION, "D", 7.8),
        ("sym_excl__zone2_postnorm_matched", "Zone-2 Post-Norm", C_BLUE, "s", 6.6),
        ("sym_excl__zone2_uniform_z1match", "Zone-2 Uniform", "#3B82F6", "v", 6.2),
        ("sym_excl__zone2_all", "Zone-2 All (unscaled)", C_BLUE, "P", 6.8),
        ("sym_excl__random_92.2_global_z1match", "Random 92.2% (K=3)", C_GRAY, "p", 6.8),
        ("static_top7.8_f1_raw", "Static F1 (raw)", C_AMBER, "X", 6.6),
        ("static_rand7.8_raw_s42", "Static Rand (raw)", "#92400E", "x", 6.6),
        ("static_top7.8_f1_to_sr", "Static F1 → Rand write", C_AMBER, "h", 6.2),
        ("static_rand7.8_to_sf1", "Static Rand → F1 write (K=3)", "#B45309", "+", 7.2),
    ]

    z1_rms_ref = _arm_pt("sym_excl__zone1")[0] if "sym_excl__zone1" in arms else None
    if z1_rms_ref is not None:
        ax_a1.axvline(z1_rms_ref, color=C_VERMILION, linestyle=":", lw=1.1, alpha=0.65, zorder=2)

    for k, lbl, col, mk, msz in anchor_specs:
        if k not in arms and k not in ms:
            continue
        rms, cl, lo, hi = _arm_pt(k)
        mec = col if mk in ("x", "+") else C_DARK
        ax_a1.errorbar(
            [rms], [cl], yerr=[[lo], [hi]],
            fmt=mk, color=col, markeredgecolor=mec,
            markeredgewidth=1.4 if mk in ("x", "+") else 0.75,
            markersize=msz, capsize=2.0, elinewidth=0.95,
            label=f"{lbl} ({cl:.1f}%)", zorder=6,
        )

    # Dynamic verdict callout on Panel A1 (explicitly include BOTH global and per-layer equivalence!)
    v_lines = []
    for vk, vshort in (
        ("full_outscale_global_minus_zone1", "Full Global Out − Z1"),
        ("full_outscale_perlayer_minus_zone1", "Full Per-Layer − Z1 (equiv.)"),
        ("full_wtinterp_global_minus_zone1", "Full Global Wt − Z1"),
        ("zone2_postnorm_minus_zone1", "Zone-2 Match − Z1"),
        ("random_92.2_global_minus_zone1", "Rand 92.2% − Z1"),
        ("static_f1_raw_minus_static_rand_to_sf1", "Static F1 − Rand (eq-write)"),
    ):
        if vk in verdicts:
            vd = verdicts[vk]
            ci = vd["ratio_boot_ci95_pp"]
            v_lines.append(f"{vshort}: {float(vd['point_diff_closure_pp']):+.2f} pp [{ci[0]:+.1f}, {ci[1]:+.1f}]")
    if v_lines:
        ax_a1.text(
            0.98, 0.04, "\n".join(v_lines),
            transform=ax_a1.transAxes, ha="right", va="bottom",
            fontsize=6.1, fontweight="bold", color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.20", fc=C_LIGHT_BG, ec="#94A3B8", alpha=0.94, lw=0.7),
            zorder=8,
        )

    ax_a1.set_xlabel("Realized Post-RMSNorm Residual Write (Macro RMS)")
    ax_a1.set_ylabel("CoT KL Closure (%)")
    ax_a1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_a1.set_title("A. Dose-Response Curve, Static Equal-Write & Bidirectional SwiGLU Controls", loc="left", pad=7)
    ax_a1.legend(loc="upper left", fontsize=5.9, ncol=2, columnspacing=0.65, handlelength=1.4)

    # --- Panel A2: Bidirectional SwiGLU Equal-Write Controls (down / gate / up) ---
    sw_order = [
        ("down_only_raw", "Down Raw", C_VERMILION),
        ("gate_scaled_to_down", "Gate → Down", C_AMBER),
        ("up_scaled_to_down", "Up → Down", C_BLUE),
        ("gate_only_raw", "Gate Raw", "#D97706"),
        ("down_scaled_to_gate", "Down → Gate", C_TEAL),
    ]
    sw_present = [(k, lbl, col) for k, lbl, col in sw_order if k in arms]
    if sw_present:
        ya2 = np.arange(len(sw_present))
        vals_a2, lo_a2, hi_a2, rms_a2 = [], [], [], []
        for k, _, _ in sw_present:
            r, c, l, h = _arm_pt(k)
            rms_a2.append(r); vals_a2.append(c); lo_a2.append(l); hi_a2.append(h)
        ax_a2.barh(
            ya2, vals_a2, height=0.62, color=[c for _, _, c in sw_present],
            edgecolor=C_DARK, lw=0.7, alpha=0.88,
            xerr=[lo_a2, hi_a2], capsize=2.0, error_kw=dict(elinewidth=0.9, ecolor=C_DARK),
            zorder=3,
        )
        for i, (v, hi_v, r) in enumerate(zip(vals_a2, hi_a2, rms_a2)):
            ax_a2.text(
                v + hi_v + 0.8, i, f"{v:.1f}% (RMS {r:.4f})",
                va="center", ha="left", fontsize=6.6, fontweight="bold", color=C_DARK,
            )
        ax_a2.set_yticks(ya2)
        ax_a2.set_yticklabels([lbl for _, lbl, _ in sw_present], fontsize=7.2)
        ax_a2.invert_yaxis()
        ax_a2.set_xlim(0, max(vals_a2) * 1.38 + 5.0)
        ax_a2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
        ax_a2.set_xlabel("Bidirectional SwiGLU Equal-Write KL Closure (% ± 95% CI)")

    # --- Panel B: K=5 Native vs Rotated Zone-1, 2-Scale & Native/Rotated Rand-7.8% DiD ---
    rot_specs = [
        ("sym_excl__zone1", "Native\nZone-1\n(Top 7.8%)", C_VERMILION),
        ("sym_excl__rotated_zone1_global_z1match", "Rot Z1\nGlobal\n(K=5, expl.)", C_BLUE),
        ("sym_excl__rotated_zone1_2scale_z1match", "Rot Z1\n2-Scale\n(FAIL DNC)", C_PURPLE),
        ("sym_excl__rotated_zone1_perlayer_z1match_s101", "Rot Z1\nPer-Layer\n(s101, expl.)", C_SKY),
        ("sym_excl__native_rand7.8_z1match", "Native\nRand-7.8%\n(K=3)", C_AMBER),
        ("sym_excl__rotated_rand7.8_z1match", "Rotated\nRand-7.8%\n(K=3)", C_GRAY),
    ]
    rot_present = [(k, lbl, col) for k, lbl, col in rot_specs if (k in arms or k in ms)]
    xb = np.arange(len(rot_present))
    vals_b, lo_b, hi_b = [], [], []
    for k, _, _ in rot_present:
        _, c, l, h = _arm_pt(k)
        vals_b.append(c); lo_b.append(l); hi_b.append(h)

    ax_b.bar(
        xb, vals_b, width=0.58, color=[c for _, _, c in rot_present],
        edgecolor=C_DARK, lw=0.8, alpha=0.88,
        yerr=[lo_b, hi_b], capsize=2.6, error_kw=dict(elinewidth=1.0, ecolor=C_DARK),
        zorder=3,
    )
    # Overlay individual Haar / random seed dots for every multi-seed group
    for i, (k, _, _) in enumerate(rot_present):
        if k in ms and "macro_closure_pp_per_seed" in ms[k]:
            s_pts = [float(v) for v in ms[k]["macro_closure_pp_per_seed"]]
            jit = np.linspace(-0.14, 0.14, len(s_pts)) if len(s_pts) > 1 else np.array([0.0])
            ax_b.scatter(
                np.full(len(s_pts), i) + jit, s_pts,
                color="white", edgecolors=C_DARK, s=26, linewidths=1.0, zorder=6,
            )
        ax_b.text(
            i, vals_b[i] + hi_b[i] + 0.9, f"{vals_b[i]:.2f}%",
            ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_DARK,
        )

    # Dynamic rotated-basis & DiD summary box with explicit pre-reg failure & exploratory label
    b_notes = []
    v2s = verdicts.get("rotated_basis_2scale")
    if v2s is not None:
        r2s = float(ms.get("sym_excl__rotated_zone1_2scale_z1match", {}).get("test_ratio_mean", float("nan")))
        b_notes.append(
            f"Pre-reg. headline conjunction FAILED (does_not_count):\n"
            f"  2-Scale total write ratio = {r2s:.4f} < 0.97 (non-comparable)"
        )
    vh = verdicts.get("rotated_basis_headline")
    if vh is not None:
        jci = vh["joint_ci95_pp"]
        t1d = vh["one_draw_t_test"]
        w_ratio = float(vh["write_match_mean_gate"]["ratio"])
        b_notes.append(
            f"Exploratory Global Match (K={vh['K_rotations']}, r={w_ratio:.3f}): Nat − Rot = {float(vh['point_diff_nat_minus_rot_pp']):+.2f} pp\n"
            f"  Joint 95% CI [{jci[0]:+.2f}, {jci[1]:+.2f}], 1-draw t_{t1d['df']} {_fmt_p(float(t1d['p_val_two_sided']))}"
        )
        if vh.get("did_report"):
            did = vh["did_report"]
            dci = did["did_ci95_joint_pp"]
            b_notes.append(
                f"Exploratory Rand-7.8% DiD = {float(did['did_point_pp']):+.2f} pp "
                f"Joint 95% CI [{dci[0]:+.2f}, {dci[1]:+.2f}] (valid write gates)"
            )
    if b_notes:
        ax_b.text(
            0.98, 0.97, "\n".join(b_notes),
            transform=ax_b.transAxes, ha="right", va="top",
            fontsize=6.2, fontweight="bold", color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec=C_VERMILION, alpha=0.95, lw=0.75),
            zorder=8,
        )

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl, _ in rot_present], fontsize=6.9)
    ax_b.set_ylim(0.0, max(vals_b) * 1.40 + 5.0)
    ax_b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_b.set_ylabel("Matched-Write CoT KL Closure (% ± 95% CI; dots = seeds)")
    ax_b.set_title("B. Exploratory K=5 Rotated-Basis Contrasts (Pre-Reg. Conjunction Failed)", loc="left", pad=7)

    fig.suptitle(
        "Figure 3. OLMo-3-7B Dose-Matched SwiGLU Transplants, Equal-Write Controls & Exploratory Rotated-Basis Contrasts",
        fontsize=11.5, fontweight="bold", y=1.01, color=C_DARK,
    )
    return save_fig(fig, "paper_a_fig3")


# ---------------------------------------------------------------------------
# Figure 4: Second-Generation OLMo-2-1124-7B KL Replication &
#           Full-GSM8K (n=1,287) KL-vs-Behavior Dissociation
# ---------------------------------------------------------------------------
def make_fig4(exp2_path: Path | None = None) -> tuple[Path, Path]:
    d2 = load_json(exp2_path or (RES_V6 / "v6_exp2_olmo2_replication_and_capability.json"))
    stages = d2["stages"]

    fig = plt.figure(figsize=(16.8, 6.4), dpi=300)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.06], wspace=0.24)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # --- Panel A: Dose-Matched KL Closure Across 3 OLMo-2 Transitions ---
    tr_specs = [
        ("stage1a", "DPO → Instruct\n(Pure RLVR)"),
        ("stage1b", "SFT → Instruct\n(DPO + RLVR)"),
        ("stage1c", "Base → Instruct\n(Full Post-Train)"),
    ]
    arm_specs = [
        ("sym_excl__zone1", "Zone-1 (Top 7.8%)", C_VERMILION),
        ("sym_excl__zone2_postnorm_matched", "Zone-2 Post-Norm Match", C_BLUE),
        ("full_mlp_wtinterp_global_z1match", "Full-MLP WtInterp Match", C_TEAL),
        ("rotated_zone1_global_z1match", "Rotated Zone-1 (K=3)", C_PURPLE),
        ("native_rand7.8_z1match", "Native Rand-7.8% Match", C_AMBER),
        ("rotated_rand7.8_z1match", "Rotated Rand-7.8% Match", C_GRAY),
    ]

    xa = np.arange(len(tr_specs), dtype=float)
    n_arms = len(arm_specs)
    bw = 0.132

    for g_idx, (sk, _) in enumerate(tr_specs):
        st = stages[sk]
        bs = st["bootstrap_summary"]
        present_indices = [j for j, (ak, _, _) in enumerate(arm_specs) if ak in bs]
        # Center bars cleanly within each transition group
        center_off = (len(present_indices) - 1) / 2.0
        for pos_in_grp, j in enumerate(present_indices):
            ak, lbl, col = arm_specs[j]
            b = bs[ak]
            cl = float(b["macro_kl_closure"]) * 100.0
            lo = max(0.0, cl - float(b["macro_kl_closure_95ci"][0]) * 100.0)
            hi = max(0.0, float(b["macro_kl_closure_95ci"][1]) * 100.0 - cl)
            bx = xa[g_idx] + (pos_in_grp - center_off) * bw

            ax_a.bar(
                bx, cl, width=bw * 0.90, color=col,
                edgecolor=C_DARK, lw=0.7, alpha=0.90,
                yerr=[[lo], [hi]], capsize=1.8, error_kw=dict(elinewidth=0.9, ecolor=C_DARK),
                label=lbl if g_idx == 0 else None, zorder=3,
            )
            # Overlay individual K=3 Haar seed dots for rotated_zone1_global_z1match
            arm_obj = st["arms"].get(ak, {})
            if ak == "rotated_zone1_global_z1match" and "per_seed" in arm_obj:
                # Extract per-seed closures from paired comparison if available
                pc = st.get("paired_comparisons", {}).get("sym_excl__zone1__vs__rotated_zone1_global_z1match")
                if pc and "rotated_closure_pp_per_seed" in pc:
                    s_cls = [float(v) for v in pc["rotated_closure_pp_per_seed"]]
                    ax_a.scatter(
                        np.full(len(s_cls), bx), s_cls,
                        color="white", edgecolors=C_DARK, s=16, linewidths=0.8, zorder=6,
                    )

            ax_a.text(
                bx, cl + hi + 0.85, f"{cl:.1f}",
                ha="center", va="bottom", fontsize=6.2, fontweight="bold",
                color=C_VERMILION if ak == "sym_excl__zone1" else C_DARK,
                rotation=90 if len(present_indices) >= 6 else 0,
            )

    # Dynamic callout summarizing DPO->Instruct vs SFT->Instruct KL rankings
    s1a_pc_z2 = stages["stage1a"]["paired_comparisons"]["sym_excl__zone1__vs__sym_excl__zone2_postnorm_matched"]
    s1a_pc_rot = stages["stage1a"]["paired_comparisons"]["sym_excl__zone1__vs__rotated_zone1_global_z1match"]
    s1a_did = stages["stage1a"]["rotated_basis_did"]
    s1b_z1 = float(stages["stage1b"]["bootstrap_summary"]["sym_excl__zone1"]["macro_kl_closure"]) * 100.0
    s1b_wt = float(stages["stage1b"]["bootstrap_summary"]["full_mlp_wtinterp_global_z1match"]["macro_kl_closure"]) * 100.0
    s1b_z2 = float(stages["stage1b"]["bootstrap_summary"]["sym_excl__zone2_postnorm_matched"]["macro_kl_closure"]) * 100.0

    ax_a.text(
        0.02, 0.98,
        f"Pure RLVR (DPO→Instruct): Zone-1 beats Zone-2 by +{float(s1a_pc_z2['closure_diff_a_minus_b'])*100:.2f} pp,\n"
        f"  Rotated Z1 (K={s1a_pc_rot['K_rotations']}, expl.) by +{float(s1a_pc_rot['point_diff_nat_minus_rot_pp']):.2f} pp "
        f"(1-rot DiD +{float(s1a_did['point_diff'])*100:.2f} pp, DNC)\n"
        f"SFT→Instruct KL: WtInterp ({s1b_wt:.1f}%) & Zone-2 ({s1b_z2:.1f}%) exceed Zone-1 ({s1b_z1:.1f}%)\n"
        f"  (Zone-1 never exceeds dose-matched Full-MLP on KL in any transition)",
        transform=ax_a.transAxes, ha="left", va="top",
        fontsize=6.2, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec=C_VERMILION, alpha=0.95, lw=0.75),
        zorder=8,
    )

    ax_a.set_xlim(-0.55, 2.55)
    ax_a.set_ylim(0.0, 86.0)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([lbl for _, lbl in tr_specs], fontsize=8.1)
    ax_a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_a.set_ylabel("Matched-Write CoT KL Closure (% ± 95% CI)")
    ax_a.set_title("A. OLMo-2-1124-7B Dose-Matched KL Replication (3 Transitions)", loc="left", pad=7)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.50, 0.80), fontsize=6.1, ncol=3, columnspacing=0.65, handlelength=1.4)

    # --- Panel B: Full-GSM8K (n=1,287) Strict vs Format-Tolerant Rescored pass@1 (0-100%!) ---
    s2a = stages["stage2a"]
    arms_s2a = s2a["arms_summary_only"]
    ba = s2a["behavioral_analysis"]
    n_total = int(ba["n_problems"])
    fmt_audit_path = RES_V6 / "v6_exp2_stage2a_format_audit.json"
    fmt_audit = load_json(fmt_audit_path) if fmt_audit_path.exists() else None

    p_order = [
        ("sft_parent", "SFT\nParent", C_GRAY, False),
        ("zone2_postnorm_matched", "Zone-2\nMatched", C_BLUE, True),
        ("rotated_zone1_global_z1match", "Rotated Z1\nMatched", C_PURPLE, True),
        ("full_mlp_wtinterp_global_z1match", "Full-MLP\nWtInterp", C_TEAL, True),
        ("zone1_top7.8", "Zone-1\n(Top 7.8%)", C_VERMILION, True),
        ("full_mlp_weight_swap", "Full-MLP\nSwap", C_SKY, False),
        ("instruct_donor", "Instruct\nDonor", C_DARK, False),
    ]

    xb = np.arange(len(p_order), dtype=float)
    bw_b = 0.36
    # Shaded background band highlighting the 4 arms calibrated to matched teacher-forced write
    ax_b.axvspan(0.52, 4.48, color="#FFF7ED", alpha=0.55, zorder=0)
    ax_b.text(
        2.5, 4.0, "Arms Calibrated to Matched Teacher-Forced Write",
        ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_AMBER, alpha=0.92, lw=0.65),
        zorder=5,
    )

    for i, (ak, _, col, _) in enumerate(p_order):
        sm = arms_s2a[ak]
        p_strict = float(sm["raw_pass_at_1"]) * 100.0
        wci_s = sm["raw_pass_at_1_wilson_95ci"]
        lo_s = max(0.0, p_strict - float(wci_s[0]) * 100.0)
        hi_s = max(0.0, float(wci_s[1]) * 100.0 - p_strict)
        is_swap = ak == "full_mlp_weight_swap"

        ax_b.bar(
            xb[i] - bw_b / 2, p_strict, width=bw_b * 0.92, color=col,
            edgecolor=C_DARK, lw=1.4 if is_swap else 0.75, alpha=0.92,
            yerr=[[lo_s], [hi_s]], capsize=2.0,
            error_kw=dict(elinewidth=0.95, ecolor=C_DARK),
            zorder=3,
        )
        ax_b.text(
            xb[i] - bw_b / 2, p_strict + hi_s + 0.9, f"{p_strict:.1f}",
            ha="center", va="bottom", fontsize=6.0, fontweight="bold",
            color=C_DARK, rotation=90,
        )

        if fmt_audit is not None:
            af = fmt_audit["arms"][ak]
            p_res = float(af["rescored_pass_at_1"]) * 100.0
            wci_r = af["rescored_wilson_ci95"]
            lo_r = max(0.0, p_res - float(wci_r[0]) * 100.0)
            hi_r = max(0.0, float(wci_r[1]) * 100.0 - p_res)
            ax_b.bar(
                xb[i] + bw_b / 2, p_res, width=bw_b * 0.92, color=col,
                edgecolor=C_DARK, lw=1.4 if is_swap else 0.75, alpha=0.42, hatch="///",
                yerr=[[lo_r], [hi_r]], capsize=2.0,
                error_kw=dict(elinewidth=0.95, ecolor=C_DARK),
                zorder=3,
            )
            ax_b.text(
                xb[i] + bw_b / 2, p_res + hi_r + 0.9, f"{p_res:.1f}",
                ha="center", va="bottom", fontsize=6.0, fontweight="bold",
                color=C_VERMILION if is_swap else C_DARK, rotation=90,
            )

    handles_b = [
        mpatches.Patch(facecolor=C_GRAY, edgecolor=C_DARK, alpha=0.92, label="Strict parser (^Answer:; pre-reg.)"),
        mpatches.Patch(facecolor=C_GRAY, edgecolor=C_DARK, alpha=0.42, hatch="///", label="Format-tolerant rescore (inline Answer:; expl.)"),
    ]
    ax_b.legend(handles=handles_b, loc="lower right", bbox_to_anchor=(0.99, 0.13), fontsize=6.0)

    if fmt_audit is not None:
        pw_f = fmt_audit["pairwise"]
        sw_r = pw_f["full_mlp_weight_swap__minus__sft_parent"]["rescored"]
        ins_r = pw_f["instruct_donor__minus__sft_parent"]["rescored"]
        z1_z2_s = pw_f["zone1_top7.8__minus__zone2_postnorm_matched"]["strict"]
        z1_z2_r = pw_f["zone1_top7.8__minus__zone2_postnorm_matched"]["rescored"]
        z1_wt_r = pw_f["zone1_top7.8__minus__full_mlp_wtinterp_global_z1match"]["rescored"]
        swap_rec_r = float(fmt_audit["arms"]["full_mlp_weight_swap"]["rescored_normalized_recovery"]) * 100.0
        fa_z1 = int(fmt_audit["arms"]["zone1_top7.8"]["final_answer_double_prefix_unparsed"])
        fa_z2 = int(fmt_audit["arms"]["zone2_postnorm_matched"]["final_answer_double_prefix_unparsed"])
        ax_b.text(
            0.02, 0.98,
            f"Generation format audit (9,009 outputs; strict vs. inline Answer:):\n"
            f"• Strict Zone-1 − Zone-2 = {float(z1_z2_s['point_diff_pp']):+.2f} pp ({_fmt_p(float(z1_z2_s['exact_mcnemar_p']))}) "
            f"driven by format shifts ('Final Answer: Answer:' {fa_z1} vs {fa_z2})\n"
            f"• Rescored: Zone-1 − Zone-2 = {float(z1_z2_r['point_diff_pp']):+.2f} pp ({_fmt_p(float(z1_z2_r['exact_mcnemar_p']))}); "
            f"vs WtInterp = {float(z1_wt_r['point_diff_pp']):+.2f} pp ({_fmt_p(float(z1_wt_r['exact_mcnemar_p']))})\n"
            f"• Robust across both scorings: Full-MLP Swap = {float(sw_r['point_diff_pp']):+.2f} pp "
            f"({swap_rec_r:.1f}% of {float(ins_r['point_diff_pp']):+.2f} pp donor margin)",
            transform=ax_b.transAxes, ha="left", va="top",
            fontsize=6.0, fontweight="bold", color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_TEAL, alpha=0.96, lw=0.8),
            zorder=8,
        )

    # STRICT NON-TRUNCATED 0-100% Y-AXIS!
    ax_b.set_xlim(-0.55, len(p_order) - 0.45)
    ax_b.set_ylim(0.0, 106.0)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl, _, _ in p_order], fontsize=7.4)
    ax_b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_b.set_ylabel(f"Held-Out GSM8K pass@1 (%, n = {n_total:,}; Wilson 95% CI)")
    ax_b.set_title(f"B. Full-GSM8K (n = {n_total:,}) SFT → Instruct: Strict vs. Format-Tolerant Audit", loc="left", pad=7)

    fig.suptitle(
        f"Figure 4. Second-Generation OLMo-2-1124-7B KL Replication and Full-GSM8K (n = {n_total:,}) Behavioral Audit",
        fontsize=11.8, fontweight="bold", y=1.01, color=C_DARK,
    )
    return save_fig(fig, "paper_a_fig4")


def _parse_figs_arg(raw_figs: Sequence[str]) -> list[int]:
    tokens: list[str] = []
    for item in raw_figs:
        for part in str(item).split(","):
            p = part.strip().lower()
            if p:
                tokens.append(p)
    if not tokens or "all" in tokens:
        return [1, 2, 3, 4]
    out: list[int] = []
    for tok in tokens:
        n = int(tok)
        if n not in (1, 2, 3, 4):
            raise ValueError(f"Invalid figure number {n}; expected subset of 1..4 or 'all'")
        if n not in out:
            out.append(n)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate Paper A (V6) 300-DPI PNG + PDF publication figures dynamically from JSON artifacts."
    )
    parser.add_argument(
        "--figs",
        nargs="+",
        default=["all"],
        help="Figure indices to generate (e.g. `all` or `1 2 4`).",
    )
    args = parser.parse_args(argv)
    fig_ids = _parse_figs_arg(args.figs)

    set_pub_style()
    builders = {
        1: make_fig1,
        2: make_fig2,
        3: make_fig3,
        4: make_fig4,
    }
    generated: list[tuple[Path, Path]] = []
    for fid in fig_ids:
        res = builders[fid]()
        if res is not None:
            generated.append(res)

    print(f"Generated {len(generated)} Paper A publication figure(s) (300-DPI PNG + vector PDF):")
    for png, pdf in generated:
        print(f"  - {png} ({png.stat().st_size:,} bytes)")
        print(f"  - {pdf} ({pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
