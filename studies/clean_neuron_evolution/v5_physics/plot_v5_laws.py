"""Generate V5.2 publication figures dynamically from persisted V4, V5, and V5.2 JSON artifacts.

Reads ALL numbers dynamically from JSON artifacts (zero hardcoded result numbers):
  - `studies/clean_neuron_evolution/results/v5_2/v5_2_e1_law1_hardened.json`
  - `studies/clean_neuron_evolution/results/v5_2/v5_2_e2_domain_and_padding_bridge.json`
  - `studies/clean_neuron_evolution/results/v5_2/v5_2_e3_causal_transplants_clean.json`
  - `studies/clean_neuron_evolution/results/v5_2/v5_2_e3_clean_exclusion_and_parity_bridge.json`
  - `studies/clean_neuron_evolution/results/v5_2/v5_2_e3_pass1_markdown_sensitivity.json`
  - `studies/clean_neuron_evolution/results/v5_2/v5_2_e4_bf16_null_and_fp32_fisher.json`
  - `studies/clean_neuron_evolution/results/v5_2/v5_2_e4_neuron_level_bf16_null.json`
  - V4 / V5 anchors where V5.2 did not supersede them:
      `results/v5/p1/olmo3-7b_inception_summary.json`
      `results/v5/p1/p1_attn_frozen_killswitch.json`
      `results/v5/p1/*_{step143000,stage1-step1413814}.json`
      `results/v5/p2/p2_*.json`
      `results/v4/v4_*.json`

Writes 4 crisp 300-DPI PNG + vector PDF figures to `studies/clean_neuron_evolution/figures/`:
  1. v5_fig1_inception_and_inverted_u.{png,pdf}
  2. v5_fig2_arch_scale_moe_phase.{png,pdf}
  3. v5_fig3_posttraining_lifecycle.{png,pdf}
  4. v5_fig4_spectral_and_double_dissoc.{png,pdf}
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
RES_V4 = ROOT / "results" / "v4"
RES_V5 = ROOT / "results" / "v5"
RES_V52 = ROOT / "results" / "v5_2"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito palette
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


def _parse_ckpt_progress_pct(family: str, ckpts: list[str], step0_x: float = 4e-4) -> list[float]:
    """Compute pretraining progress (%) dynamically from checkpoint revision strings."""
    if family == "olmo2-1b":
        total_b = 4000.0
        pcts = []
        for c in ckpts:
            if c == "main":
                pcts.append(100.0)
            else:
                m = re.search(r"tokens(\d+)B", c)
                tok_b = float(m.group(1)) if m else 0.0
                pcts.append(step0_x if tok_b <= 0 else (tok_b / total_b) * 100.0)
        return pcts

    steps = []
    for c in ckpts:
        m = re.search(r"step(\d+)", c)
        steps.append(float(m.group(1)) if m else 0.0)
    max_step = max(steps) if max(steps) > 0 else 1.0
    return [step0_x if s <= 0 else (s / max_step) * 100.0 for s in steps]


def _parse_params_from_model_id(model_id: str) -> float:
    """Parse approximate parameter count from HF model_id when n_params_approx is absent."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*([mMbB])\b", model_id.replace("-", " "))
    if not m:
        raise ValueError(f"Cannot parse parameter count from {model_id}")
    val = float(m.group(1))
    unit = m.group(2).lower()
    return val * (1e6 if unit == "m" else 1e9)


def _get_e3_arm_rms(arm_dict: dict[str, Any]) -> float:
    """Extract realized post-RMSNorm residual write RMS for deterministic or multiseed E3 arms."""
    if "perturbation_stats" in arm_dict:
        return float(arm_dict["perturbation_stats"]["macro_mean_post_rmsnorm_write_rms"])
    if "perturbation_summary_across_seeds" in arm_dict:
        return float(arm_dict["perturbation_summary_across_seeds"]["macro_mean_post_rmsnorm_write_rms_mean"])
    raise KeyError(f"No post-RMSNorm write RMS field found in E3 arm keys: {list(arm_dict.keys())}")


# ---------------------------------------------------------------------------
# Figure 1: Regularity 1 — E1 Pure-fp32 Trajectories, Energy Controls & Inception
# ---------------------------------------------------------------------------
def make_fig1() -> tuple[Path, Path]:
    e1 = load_json(RES_V52 / "v5_2_e1_law1_hardened.json")
    p1_dir = RES_V5 / "p1"
    d_o3_p1 = load_json(p1_dir / "olmo3-7b_inception_summary.json")
    ks = load_json(p1_dir / "p1_attn_frozen_killswitch.json")

    model_specs = [
        ("olmo3-7b", "OLMo-3-7B (4 ckpts)", C_VERMILION, "D", 0.94),
        ("olmo2-1b", "OLMo-2-1B (3 ckpts)", C_AMBER, "^", 1.00),
        ("pythia-6.9b", "Pythia-6.9B (5 ckpts)", C_BLUE, "s", 1.04),
        ("pythia-160m", "Pythia-160M (5 ckpts)", C_TEAL, "o", 1.11),
    ]
    step0_x = 1.5e-2  # Visual anchor for step0 on log progress axis (0.015% visually separated left of 0.28%)

    fig = plt.figure(figsize=(16.6, 10.0), dpi=300)
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.05, 1.05],
        height_ratios=[1.08, 0.96],
        wspace=0.26,
        hspace=0.38,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # --- Panel A: E1 Count-Matched Single-Layer Trajectories (cond_mean solid, zero dashed + per-layer dots) ---
    ax_a.axhline(1.0, color=C_DARK, linestyle=":", linewidth=1.1, zorder=1)
    ax_a.axvline(step0_x * 3.8, color="#CBD5E1", linestyle="-", linewidth=1.0, zorder=1)
    ax_a.axvspan(0.22, 6.5, color="#FEF3C7", alpha=0.45, zorder=0)

    n_eval_articles = int(e1["models"]["olmo3-7b"]["bootstrap"]["n_unique_eval_articles"])

    for mkey, label, col, mk, x_jit in model_specs:
        md = e1["models"][mkey]
        ckpts = list(md["by_checkpoint"].keys())
        xs_raw = _parse_ckpt_progress_pct(mkey, ckpts, step0_x=step0_x)
        # Apply gentle multiplicative dodge only at shared step0 / 100% endpoints to prevent CI collision
        xs = [x * x_jit if (i == 0 or x >= 99.0) else x for i, x in enumerate(xs_raw)]

        bc = md["bootstrap"]["families"]["cond_mean"]["mean_rot_over_nat"]["by_checkpoint"]
        bz = md["bootstrap"]["families"]["zero"]["mean_rot_over_nat"]["by_checkpoint"]

        yc = [float(bc[c]["point"]) for c in ckpts]
        yc_lo = [max(0.0, float(bc[c]["point"]) - float(bc[c]["ci_low"])) for c in ckpts]
        yc_hi = [max(0.0, float(bc[c]["ci_high"]) - float(bc[c]["point"])) for c in ckpts]

        yz = [float(bz[c]["point"]) for c in ckpts]
        yz_lo = [max(0.0, float(bz[c]["point"]) - float(bz[c]["ci_low"])) for c in ckpts]
        yz_hi = [max(0.0, float(bz[c]["ci_high"]) - float(bz[c]["point"])) for c in ckpts]

        # Per-layer individual cond_mean dots to expose layer heterogeneity
        for xi, c in zip(xs, ckpts):
            layers_dict = md["by_checkpoint"][c]["layers"]
            lvals = [float(layers_dict[l]["layer_summary"]["rot_over_nat_cond_mean"]["mean"])
                     for l in sorted(layers_dict.keys(), key=int)]
            ax_a.scatter(
                [xi] * len(lvals), lvals,
                color=col, marker=mk, s=16, alpha=0.33, edgecolors="none", zorder=2,
            )

        # Solid line: cond_mean + 95% CI
        ax_a.errorbar(
            xs, yc, yerr=[yc_lo, yc_hi],
            color=col, marker=mk, linestyle="-", linewidth=2.1, markersize=5.8,
            markeredgecolor="white", markeredgewidth=0.6, capsize=2.3, elinewidth=1.1,
            zorder=5,
        )
        # Dashed line: zero-ablation + 95% CI
        ax_a.errorbar(
            xs, yz, yerr=[yz_lo, yz_hi],
            color=col, marker=mk, linestyle="--", linewidth=1.3, markersize=4.8,
            markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.1,
            alpha=0.80, capsize=1.8, elinewidth=0.9, zorder=4,
        )

    # Dynamic key annotations for Panel A
    o3_bc = e1["models"]["olmo3-7b"]["bootstrap"]["families"]["cond_mean"]["mean_rot_over_nat"]["by_checkpoint"]
    o3_bz = e1["models"]["olmo3-7b"]["bootstrap"]["families"]["zero"]["mean_rot_over_nat"]["by_checkpoint"]
    o3_fin_layers = e1["models"]["olmo3-7b"]["by_checkpoint"]["stage1-step1413814"]["layers"]
    o3_l12 = float(o3_fin_layers["12"]["layer_summary"]["rot_over_nat_cond_mean"]["mean"])
    o3_l20 = float(o3_fin_layers["20"]["layer_summary"]["rot_over_nat_cond_mean"]["mean"])

    p160_bc = e1["models"]["pythia-160m"]["bootstrap"]["families"]["cond_mean"]["mean_rot_over_nat"]["by_checkpoint"]
    p160_fin_layers = e1["models"]["pythia-160m"]["by_checkpoint"]["step143000"]["layers"]
    p160_l5 = float(p160_fin_layers["5"]["layer_summary"]["rot_over_nat_cond_mean"]["mean"])
    p160_l10 = float(p160_fin_layers["10"]["layer_summary"]["rot_over_nat_cond_mean"]["mean"])

    p69_bz = e1["models"]["pythia-6.9b"]["bootstrap"]["families"]["zero"]["mean_rot_over_nat"]["by_checkpoint"]
    p69_bc = e1["models"]["pythia-6.9b"]["bootstrap"]["families"]["cond_mean"]["mean_rot_over_nat"]["by_checkpoint"]

    o3_xs = _parse_ckpt_progress_pct("olmo3-7b", list(e1["models"]["olmo3-7b"]["by_checkpoint"].keys()), step0_x=step0_x)
    p69_xs = _parse_ckpt_progress_pct("pythia-6.9b", list(e1["models"]["pythia-6.9b"]["by_checkpoint"].keys()), step0_x=step0_x)

    ax_a.annotate(
        f"OLMo-3 peaks:\n{float(o3_bc['stage1-step4000']['point']):.1f}× cond / {float(o3_bz['stage1-step28000']['point']):.1f}× zero",
        xy=(o3_xs[1], float(o3_bc["stage1-step4000"]["point"])),
        xytext=(0.055, 29.0),
        fontsize=7.4, fontweight="bold", color=C_VERMILION,
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=0.9, connectionstyle="arc3,rad=-0.10"),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_VERMILION, alpha=0.95, lw=0.7),
    )
    ax_a.annotate(
        f"Pythia-160M cond_mean:\nmonotonic rise → {float(p160_bc['step143000']['point']):.2f}×\n(L5={p160_l5:.1f}×, L10={p160_l10:.1f}×)",
        xy=(100.0 * 1.11, float(p160_bc["step143000"]["point"])),
        xytext=(8.0, 14.5),
        fontsize=7.3, fontweight="bold", color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_TEAL, alpha=0.94, lw=0.7),
    )
    ax_a.annotate(
        f"OLMo-3 final cond: {float(o3_bc['stage1-step1413814']['point']):.2f}×\n(L12={o3_l12:.2f}×, L20={o3_l20:.2f}×)",
        xy=(100.0 * 0.94, float(o3_bc["stage1-step1413814"]["point"])),
        xytext=(9.0, 0.44),
        fontsize=7.3, fontweight="bold", color=C_VERMILION,
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=0.9, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_VERMILION, alpha=0.94, lw=0.7),
    )
    ax_a.annotate(
        f"Pythia-6.9B zero <1×\n({float(p69_bz['step2000']['point']):.2f}× → {float(p69_bz['step143000']['point']):.2f}×)",
        xy=(p69_xs[2], float(p69_bz["step2000"]["point"])),
        xytext=(0.075, 0.42),
        fontsize=7.3, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9, connectionstyle="arc3,rad=0.08"),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_BLUE, alpha=0.94, lw=0.7),
    )
    ax_a.annotate(
        f"Pythia-6.9B cond:\n{float(p69_bc['step2000']['point']):.1f}× → {float(p69_bc['step143000']['point']):.2f}×",
        xy=(p69_xs[2], float(p69_bc["step2000"]["point"])),
        xytext=(3.2, 32.0),
        fontsize=7.3, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85, connectionstyle="arc3,rad=0.15"),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_BLUE, alpha=0.92, lw=0.65),
    )

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(step0_x * 0.60, 175.0)
    ax_a.set_ylim(0.32, 95.0)
    ax_a.set_xticks([step0_x, 0.3, 1.0, 5.0, 20.0, 100.0])
    ax_a.set_xticklabels(["step0", "0.3%", "1%", "5%", "20%", "100%"])
    ax_a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_a.set_xlabel("Pretraining Progress (log scale; step0 at left)")
    ax_a.set_ylabel("Mean Layer Rot / Nat KL Ratio (q = 92.2%)")
    ax_a.set_title("A. E1 Pure-fp32 Count-Matched Trajectories (Single-Layer, K = 5)", loc="left", pad=7)

    handles_a = [
        mlines.Line2D([], [], color=col, marker=mk, ls="-", lw=2.0, ms=5.5, label=lbl)
        for _, lbl, col, mk, _ in model_specs
    ] + [
        mlines.Line2D([], [], color=C_DARK, ls="-", lw=2.0, marker="o", ms=4.5, label="cond_mean (solid) + layer dots"),
        mlines.Line2D([], [], color=C_DARK, ls="--", lw=1.3, marker="o", mfc="white", ms=4.5, label="zero (dashed)"),
    ]
    ax_a.legend(handles=handles_a, loc="upper center", fontsize=6.9, ncol=3, columnspacing=0.9, handlelength=1.8)

    # --- Panel B: E1 Energy-Matched Controls (EM-cond solid, EM-zero dashed) ---
    ax_b.axhline(1.0, color=C_DARK, linestyle=":", linewidth=1.2, zorder=1)
    ax_b.axvline(step0_x * 3.8, color="#CBD5E1", linestyle="-", linewidth=1.0, zorder=1)
    ax_b.axvspan(0.22, 6.5, color="#FEF3C7", alpha=0.45, zorder=0)

    step0_em_vals = []
    for mkey, label, col, mk, x_jit in model_specs:
        md = e1["models"][mkey]
        ckpts = list(md["by_checkpoint"].keys())
        xs_raw = _parse_ckpt_progress_pct(mkey, ckpts, step0_x=step0_x)
        xs = [x * x_jit if (i == 0 or x >= 99.0) else x for i, x in enumerate(xs_raw)]

        bec = md["bootstrap"]["families"]["energy_matched_cond_mean"]["mean_rot_over_nat"]["by_checkpoint"]
        bez = md["bootstrap"]["families"]["energy_matched_zero"]["mean_rot_over_nat"]["by_checkpoint"]

        yec = [float(bec[c]["point"]) for c in ckpts]
        yec_lo = [max(0.0, float(bec[c]["point"]) - float(bec[c]["ci_low"])) for c in ckpts]
        yec_hi = [max(0.0, float(bec[c]["ci_high"]) - float(bec[c]["point"])) for c in ckpts]

        yez = [float(bez[c]["point"]) for c in ckpts]
        yez_lo = [max(0.0, float(bez[c]["point"]) - float(bez[c]["ci_low"])) for c in ckpts]
        yez_hi = [max(0.0, float(bez[c]["ci_high"]) - float(bez[c]["point"])) for c in ckpts]

        step0_em_vals.extend([yec[0], yez[0]])

        ax_b.errorbar(
            xs, yec, yerr=[yec_lo, yec_hi],
            color=col, marker=mk, linestyle="-", linewidth=2.1, markersize=5.8,
            markeredgecolor="white", markeredgewidth=0.6, capsize=2.3, elinewidth=1.1,
            zorder=5,
        )
        ax_b.errorbar(
            xs, yez, yerr=[yez_lo, yez_hi],
            color=col, marker=mk, linestyle="--", linewidth=1.3, markersize=4.8,
            markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.1,
            alpha=0.82, capsize=1.8, elinewidth=0.9, zorder=4,
        )

    # Dynamic callouts for Panel B
    o3_ec = e1["models"]["olmo3-7b"]["bootstrap"]["families"]["energy_matched_cond_mean"]["mean_rot_over_nat"]["by_checkpoint"]
    o2_ec = e1["models"]["olmo2-1b"]["bootstrap"]["families"]["energy_matched_cond_mean"]["mean_rot_over_nat"]["by_checkpoint"]
    o2_ez = e1["models"]["olmo2-1b"]["bootstrap"]["families"]["energy_matched_zero"]["mean_rot_over_nat"]["by_checkpoint"]
    p69_ec = e1["models"]["pythia-6.9b"]["bootstrap"]["families"]["energy_matched_cond_mean"]["mean_rot_over_nat"]["by_checkpoint"]
    p160_ec = e1["models"]["pythia-160m"]["bootstrap"]["families"]["energy_matched_cond_mean"]["mean_rot_over_nat"]["by_checkpoint"]
    p69_ez = e1["models"]["pythia-6.9b"]["bootstrap"]["families"]["energy_matched_zero"]["mean_rot_over_nat"]["by_checkpoint"]

    ax_b.annotate(
        f"step0: {min(step0_em_vals):.2f}–{max(step0_em_vals):.2f}×\n(vanishes under\nEM prefix control)",
        xy=(step0_x, 0.99),
        xytext=(0.068, 0.14),
        fontsize=7.3, fontweight="bold", color=C_DARK,
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.9, connectionstyle="arc3,rad=-0.15"),
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec="#64748B", alpha=0.95, lw=0.75),
    )
    ax_b.annotate(
        f"EM-cond peaks early (4/4):\nO3 {float(o3_ec['stage1-step28000']['point']):.2f}×, O2 {float(o2_ec['stage1-step10000-tokens21B']['point']):.2f}×\nP6.9B {float(p69_ec['step512']['point']):.2f}×, P160M {float(p160_ec['step512']['point']):.2f}×",
        xy=(o3_xs[2], float(o3_ec["stage1-step28000"]["point"])),
        xytext=(0.065, 2.35),
        fontsize=7.2, fontweight="bold", color=C_VERMILION,
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=0.9, connectionstyle="arc3,rad=-0.08"),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_VERMILION, alpha=0.94, lw=0.7),
    )
    ax_b.annotate(
        f"OLMo-2 EM-zero\nmonotonic → {float(o2_ez['main']['point']):.2f}×",
        xy=(100.0, float(o2_ez["main"]["point"])),
        xytext=(5.2, 3.05),
        fontsize=7.3, fontweight="bold", color="#B45309",
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=0.9, connectionstyle="arc3,rad=-0.08"),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_AMBER, alpha=0.94, lw=0.7),
    )
    ax_b.annotate(
        f"Final EM-cond (100%):\nO3 {float(o3_ec['stage1-step1413814']['point']):.2f}×, P6.9B {float(p69_ec['step143000']['point']):.2f}×\n(P160M {float(p160_ec['step143000']['point']):.2f}×, O2 {float(o2_ec['main']['point']):.2f}×)",
        xy=(100.0 * 0.94, float(o3_ec["stage1-step1413814"]["point"])),
        xytext=(7.0, 0.085),
        fontsize=7.2, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_BLUE, alpha=0.94, lw=0.7),
    )
    ax_b.annotate(
        f"P6.9B EM-zero: {float(p69_ez['step2000']['point']):.2f}×",
        xy=(p69_xs[2], float(p69_ez["step2000"]["point"])),
        xytext=(3.2, 0.048),
        fontsize=7.0, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85, connectionstyle="arc3,rad=0.10"),
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90),
    )
    ax_b.text(
        0.02, 0.02,
        f"95% CIs resample {n_eval_articles} eval articles (layers & K=5 rotations fixed)",
        transform=ax_b.transAxes, ha="left", va="bottom", fontsize=7.0, style="italic", color=C_GRAY,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.90),
    )

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(step0_x * 0.60, 175.0)
    ax_b.set_ylim(0.024, 8.8)
    ax_b.set_xticks([step0_x, 0.3, 1.0, 5.0, 20.0, 100.0])
    ax_b.set_xticklabels(["step0", "0.3%", "1%", "5%", "20%", "100%"])
    ax_b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_b.set_xlabel("Pretraining Progress (log scale; step0 at left)")
    ax_b.set_ylabel("Energy-Matched Rot / Nat KL Ratio")
    ax_b.set_title("B. E1 Pure-fp32 Energy-Matched Controls (EM-cond & EM-zero)", loc="left", pad=7)

    handles_b = [
        mlines.Line2D([], [], color=C_DARK, ls="-", lw=2.0, marker="o", ms=4.5, label="EM-cond (solid)"),
        mlines.Line2D([], [], color=C_DARK, ls="--", lw=1.3, marker="o", mfc="white", ms=4.5, label="EM-zero (dashed)"),
    ]
    ax_b.legend(handles=handles_b, loc="upper center", fontsize=7.3, ncol=2)

    # --- Panel C: OLMo-3-7B SwiGLU Bilinear Alignment |cos(w_g, w_u)| ---
    tl_o3 = d_o3_p1["timeline"]
    step0_c = 4e-4
    xs_o3_p1 = _parse_ckpt_progress_pct("olmo3-7b", [pt["ckpt"] for pt in tl_o3], step0_x=step0_c)
    b_rare = [float(pt["swiglu_B_rare"]) for pt in tl_o3]
    b_bulk = [float(pt["swiglu_B_bulk"]) for pt in tl_o3]

    ax_c.plot(xs_o3_p1, b_rare, color=C_VERMILION, marker="D", lw=2.1, ms=5.8,
              markeredgecolor="white", markeredgewidth=0.5, label="Rare Tail (Top 1%)")
    ax_c.plot(xs_o3_p1, b_bulk, color=C_BLUE, marker="o", lw=2.1, ms=5.8, linestyle="--",
              markeredgecolor="white", markeredgewidth=0.5, label="Bulk (Bottom 92.2%)")
    ax_c.fill_between(xs_o3_p1, b_bulk, b_rare, color=C_VERMILION, alpha=0.10)
    ax_c.axvline(7.5e-4, color="#CBD5E1", linestyle="-", linewidth=0.9)

    ax_c.annotate(
        f"step0: {b_rare[0]:.3f}",
        xy=(xs_o3_p1[0], b_rare[0]), xytext=(xs_o3_p1[0] * 4.5, b_rare[0] + 0.028),
        fontsize=7.8, color=C_DARK,
        arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.8),
    )
    ax_c.annotate(
        f"{b_rare[-1]:.3f} ({b_rare[-1] / b_bulk[-1]:.2f}× bulk)",
        xy=(xs_o3_p1[-1], b_rare[-1]), xytext=(1.2, b_rare[-1] + 0.014),
        fontsize=8.0, fontweight="bold", color=C_VERMILION,
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=0.9),
    )
    ax_c.annotate(
        f"bulk: {b_bulk[-1]:.3f}",
        xy=(xs_o3_p1[-1], b_bulk[-1]), xytext=(8.5, b_bulk[-1] - 0.032),
        fontsize=8.0, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
    )

    ax_c.set_xscale("log")
    ax_c.set_xlim(step0_c * 0.65, 185.0)
    ax_c.set_ylim(0.0, max(b_rare) * 1.28)
    ax_c.set_xticks([step0_c, 0.01, 0.1, 1.0, 10.0, 100.0])
    ax_c.set_xticklabels(["step0", "0.01%", "0.1%", "1%", "10%", "100%"])
    ax_c.set_xlabel("OLMo-3-7B Pretraining Progress (P1 Anchor)")
    ax_c.set_ylabel("Mean |cos(w_g, w_u)|")
    ax_c.set_title("C. OLMo-3-7B SwiGLU Bilinear Alignment |cos(w_g, w_u)|", loc="left", pad=7)
    ax_c.legend(loc="upper left", fontsize=7.8)

    # --- Panel D: Attention-Frozen Kill-Switch (Mean-Ablation) ---
    t_full = ks["arms"]["arm1_full"]["trajectory"]
    t_frz = ks["arms"]["arm2_attn_frozen"]["trajectory"]
    steps_ks = [int(pt["step"]) for pt in t_full]
    y_full = [float(pt["ablation_922"]["mean_ablation"]["rot_over_nat_kl"]) for pt in t_full]
    y_frz = [float(pt["ablation_922"]["mean_ablation"]["rot_over_nat_kl"]) for pt in t_frz]
    z_full_end = float(t_full[-1]["ablation_922"]["zero_ablation"]["rot_over_nat_kl"])
    z_frz_end = float(t_frz[-1]["ablation_922"]["zero_ablation"]["rot_over_nat_kl"])
    ind_full_512 = float(t_full[-1]["induction"]["max_head_score"])
    ind_frz_512 = float(t_frz[-1]["induction"]["max_head_score"])
    ind_full_pk = max(float(pt["induction"]["max_head_score"]) for pt in t_full)
    ind_frz_pk = max(float(pt["induction"]["max_head_score"]) for pt in t_frz)

    ax_d.plot(steps_ks, y_full, color=C_BLUE, marker="o", lw=2.2, ms=6.0,
              markeredgecolor="white", markeredgewidth=0.5, label="Arm 1: Full Training")
    ax_d.plot(steps_ks, y_frz, color=C_GREEN, marker="s", lw=2.2, ms=6.0, linestyle="--",
              markeredgecolor="white", markeredgewidth=0.5, label="Arm 2: Attention Frozen")
    ax_d.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.0)

    level_pct = (y_frz[-1] / y_full[-1]) * 100.0
    gain_pct = ((y_frz[-1] - y_frz[0]) / (y_full[-1] - y_full[0])) * 100.0

    ax_d.annotate(
        f"{y_full[-1]:.2f}×",
        xy=(steps_ks[-1], y_full[-1]), xytext=(steps_ks[-1] - 58, y_full[-1] + 0.45),
        fontsize=8.2, fontweight="bold", color=C_BLUE,
    )
    ax_d.annotate(
        f"{y_frz[-1]:.2f}× ({level_pct:.0f}% level / {gain_pct:.0f}% gain)",
        xy=(steps_ks[-1], y_frz[-1]), xytext=(278, 4.95),
        fontsize=7.8, fontweight="bold", color=C_GREEN,
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_GREEN, alpha=0.95, lw=0.7),
    )
    ax_d.text(
        195, 1.30,
        f"step0: {y_full[0]:.2f}× → step512\n"
        f"Matched step512 induction: {ind_frz_512:.3f} vs {ind_full_512:.3f}\n"
        f"(peak: {ind_frz_pk:.3f} vs {ind_full_pk:.3f})\n"
        f"Caveat: zero-ablation <1× ({z_frz_end:.2f}× vs {z_full_end:.2f}×)",
        fontsize=7.2, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.26", fc=C_LIGHT_BG, ec="#94A3B8", lw=0.75),
    )

    ax_d.set_xlim(-22, 575)
    ax_d.set_ylim(0.5, max(y_full) * 1.18)
    ax_d.set_xticks(steps_ks)
    ax_d.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_d.set_xlabel("Training Steps (Pythia-160M from step0)")
    ax_d.set_ylabel("Rot / Nat KL (Mean-Ablation, q = 92.2%)")
    ax_d.set_title("D. Attention-Frozen Kill-Switch (Mean-Ablation)", loc="left", pad=7)
    ax_d.legend(loc="upper left", fontsize=7.8)

    fig.suptitle(
        "Regularity 1: Pure-fp32 Single-Layer Pretraining Trajectories, Energy Controls & Inception Mechanisms (E1 + P1)",
        fontsize=12.0, fontweight="bold", y=0.985, color=C_DARK,
    )
    return save_fig(fig, "v5_fig1_inception_and_inverted_u")


# ---------------------------------------------------------------------------
# Figure 2: Regularity 2 — Scale × Arch × MoE Phase Split & E2 Domain / Padding Controls
# ---------------------------------------------------------------------------
def make_fig2() -> tuple[Path, Path]:
    p2_dir = RES_V5 / "p2"
    p1_dir = RES_V5 / "p1"
    e2 = load_json(RES_V52 / "v5_2_e2_domain_and_padding_bridge.json")

    p2_70m = load_json(p2_dir / "p2_pythia70m.json")
    p2_410m = load_json(p2_dir / "p2_pythia410m.json")
    p2_1p4b = load_json(p2_dir / "p2_pythia1.4b.json")
    p2_12b = load_json(p2_dir / "p2_pythia12b.json")
    p2_olmo1 = load_json(p2_dir / "p2_olmo1-7b.json")
    p2_olmoe = load_json(p2_dir / "p2_olmoe-1b-7b.json")

    v4_160m_qb = load_json(RES_V4 / "v4_quantile_bpr_pythia160m.json")
    v4_160m_sm = load_json(RES_V4 / "v4_pythia160m_summary.json")
    p1_160m_fin = load_json(p1_dir / "pythia160m_step143000.json")

    v4_6p9b_qb = load_json(RES_V4 / "v4_quantile_bpr_pythia6.9b.json")
    v4_6p9b_sm = load_json(RES_V4 / "v4_pythia6.9b_summary.json")
    p1_6p9b_fin = load_json(p1_dir / "pythia6.9b_step143000.json")

    v4_o3_qb = load_json(RES_V4 / "v4_quantile_bpr_olmo3-7b.json")
    v4_o3_sm = load_json(RES_V4 / "v4_olmo3-7b_summary.json")
    p1_o3_fin = load_json(p1_dir / "olmo3-7b_stage1-step1413814.json")

    def p2_entry(label: str, d: dict[str, Any]) -> dict[str, Any]:
        z = d["measurement_C_ablation"]["zero_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]
        m = d["measurement_C_ablation"]["mean_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]
        return {
            "label": label,
            "n_params": float(d["n_params_approx"]),
            "f1_lr": float(d["measurement_B_f1_init"]["overall"]["top_1pct"]["F1_learned_ratio_mean"]),
            "d_align": float(d["measurement_D_halign"]["Delta_align_5pct_mean"]),
            "zero_nll": float(z["loss_ratio_rot_over_native"]),
            "mean_nll": float(m["loss_ratio_rot_over_native"]),
            "mean_kl": float(m["kl_ratio_rot_over_native"]),
        }

    def v4_p1_entry(label: str, qb: dict[str, Any], sm: dict[str, Any], p1: dict[str, Any], ckpt_5: str) -> dict[str, Any]:
        ab = p1["clock3_ablation_922"]
        return {
            "label": label,
            "n_params": _parse_params_from_model_id(qb["meta"]["model_id"]),
            "f1_lr": float(qb["measurement_b_f1_init"]["overall"]["top_1pct"]["F1_learned_ratio_mean"]),
            "d_align": float(sm["cohorts"]["rare_tail"]["p2_h_align"]["by_ckpt"][ckpt_5]["probe_minus_neuron_ci"]["mean"]),
            "zero_nll": float(ab["zero_ablation"]["rot_over_nat_delta_nll"]),
            "mean_nll": float(ab["mean_ablation"]["rot_over_nat_delta_nll"]),
            "mean_kl": float(ab["mean_ablation"]["rot_over_nat_kl"]),
        }

    pythia_ladder = [
        p2_entry("Pythia\n70M", p2_70m),
        v4_p1_entry("Pythia\n160M", v4_160m_qb, v4_160m_sm, p1_160m_fin, "step7000"),
        p2_entry("Pythia\n410M", p2_410m),
        p2_entry("Pythia\n1.4B", p2_1p4b),
        v4_p1_entry("Pythia\n6.9B", v4_6p9b_qb, v4_6p9b_sm, p1_6p9b_fin, "step7000"),
        p2_entry("Pythia\n12B", p2_12b),
    ]
    olmo1_e = p2_entry("OLMo-1\n7B", p2_olmo1)
    olmo3_e = v4_p1_entry("OLMo-3\n7B", v4_o3_qb, v4_o3_sm, p1_o3_fin, "stage1-step71000")

    olmoe_iz_d = p2_olmoe["measurement_C_ablation"]["intra_expert"]["zero_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]
    olmoe_im_d = p2_olmoe["measurement_C_ablation"]["intra_expert"]["mean_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]
    olmoe_lz_d = p2_olmoe["measurement_C_ablation"]["layer_wide"]["zero_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]
    olmoe_lm_d = p2_olmoe["measurement_C_ablation"]["layer_wide"]["mean_ablation"]["targets"]["all_4_layers"]["by_q"]["q_0.922"]

    olmoe_intra_z = float(olmoe_iz_d["loss_ratio_rot_over_native"])
    olmoe_intra_m = float(olmoe_im_d["loss_ratio_rot_over_native"])
    olmoe_lw_z = float(olmoe_lz_d["loss_ratio_rot_over_native"])
    olmoe_lw_m = float(olmoe_lm_d["loss_ratio_rot_over_native"])
    olmoe_lw_nat_pct = float(olmoe_lz_d["pct_loss_increase_native"])
    olmoe_nparams = float(p2_olmoe["n_params_approx"])
    olmoe_f1_intra = float(p2_olmoe["measurement_B_f1_init"]["overall"]["intra_expert"]["top_1pct"]["F1_learned_ratio_mean"])
    olmoe_d_align = float(p2_olmoe["measurement_D_halign"]["Delta_align_5pct_mean"])
    n_star_m = float(p2_410m["n_params_approx"]) / 1e6

    fig = plt.figure(figsize=(17.0, 10.6), dpi=300)
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[0.95, 1.25],
        height_ratios=[1.05, 1.00],
        wspace=0.25,
        hspace=0.40,
    )
    # Strict (A, B, C, D) reading order: gs[0,0]=A (stacked A1/A2), gs[0,1]=B, gs[1,0]=C, gs[1,1]=D
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], hspace=0.14)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0], sharex=ax_a1)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # --- Panel A (gs[0,0]): Scale Ladder F1_learned & Delta_align ---
    px = [e["n_params"] for e in pythia_ladder]
    pf1 = [e["f1_lr"] for e in pythia_ladder]
    pda = [e["d_align"] for e in pythia_ladder]

    ax_a1.plot(px, pf1, color=C_BLUE, marker="o", lw=2.1, ms=5.8,
               markeredgecolor="white", markeredgewidth=0.6, label="Pythia (GELU)")
    ax_a1.scatter([olmo1_e["n_params"]], [olmo1_e["f1_lr"]], color=C_AMBER, marker="s", s=54,
                  edgecolors=C_DARK, linewidths=0.7, zorder=5,
                  label=f"OLMo-1-7B ({olmo1_e['f1_lr']:.2f}×)")
    ax_a1.scatter([olmo3_e["n_params"] * 1.12], [olmo3_e["f1_lr"]], color=C_VERMILION, marker="D", s=50,
                  edgecolors=C_DARK, linewidths=0.7, zorder=5,
                  label=f"OLMo-3-7B ({olmo3_e['f1_lr']:.2f}×)")
    ax_a1.scatter([olmoe_nparams * 0.88], [olmoe_f1_intra], color=C_GREEN, marker="^", s=62,
                  edgecolors=C_DARK, linewidths=0.7, zorder=5,
                  label=f"OLMoE IE ({olmoe_f1_intra:.2f}×)")
    ax_a1.axhline(1.0, color=C_GRAY, linestyle=":", lw=1.0)

    ax_a1.annotate(f"{pf1[0]:.2f}×", (px[0], pf1[0]), xytext=(px[0] * 0.85, pf1[0] + 0.34),
                   fontsize=7.4, fontweight="bold", color=C_BLUE)
    ax_a1.annotate(f"{pf1[1]:.2f}×", (px[1], pf1[1]), xytext=(px[1] * 0.82, pf1[1] - 0.30),
                   fontsize=7.2, color=C_BLUE,
                   bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
    ax_a1.annotate(f"{pf1[-1]:.2f}×", (px[-1], pf1[-1]), xytext=(px[-1] * 0.90, pf1[-1] + 0.25),
                   ha="center", fontsize=7.6, fontweight="bold", color=C_BLUE)

    ax_a1.set_xscale("log")
    ax_a1.set_ylim(0.65, max(pf1) * 1.28)
    ax_a1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_a1.set_ylabel("F1_learned (Top 1%)")
    ax_a1.set_title("A. Scale Ladder (Pythia 70M–12B, OLMo, OLMoE): F1 & Δ_align", loc="left", pad=7)
    ax_a1.legend(loc="upper left", fontsize=6.7, ncol=2, columnspacing=0.8)
    plt.setp(ax_a1.get_xticklabels(), visible=False)

    ax_a2.plot(px, pda, color=C_BLUE, marker="o", lw=2.1, ms=5.8,
               markeredgecolor="white", markeredgewidth=0.6)
    ax_a2.scatter([olmo1_e["n_params"]], [olmo1_e["d_align"]], color=C_AMBER, marker="s", s=54,
                  edgecolors=C_DARK, linewidths=0.7, zorder=5)
    ax_a2.scatter([olmo3_e["n_params"] * 1.12], [olmo3_e["d_align"]], color=C_VERMILION, marker="D", s=50,
                  edgecolors=C_DARK, linewidths=0.7, zorder=5)
    ax_a2.scatter([olmoe_nparams * 0.88], [olmoe_d_align], color=C_GREEN, marker="^", s=62,
                  edgecolors=C_DARK, linewidths=0.7, zorder=5)

    ax_a2.annotate(f"+{pda[0]:.3f}", (px[0], pda[0]), xytext=(px[0] * 1.05, pda[0] + 0.032),
                   fontsize=7.4, fontweight="bold", color=C_BLUE)
    ax_a2.annotate(f"+{pda[-1]:.3f}", (px[-1], pda[-1]), xytext=(px[-1] * 0.92, pda[-1] + 0.032),
                   ha="center", fontsize=7.6, fontweight="bold", color=C_BLUE)
    ax_a2.annotate(
        f"OLMoE: +{olmoe_d_align:.3f}",
        xy=(olmoe_nparams * 0.88, olmoe_d_align), xytext=(0.45e9, olmoe_d_align - 0.020),
        fontsize=7.4, fontweight="bold", color=C_GREEN,
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9),
    )

    ax_a2.set_xscale("log")
    ax_a2.set_xlim(4.5e7, 2.2e10)
    ax_a2.set_ylim(0.04, max(olmoe_d_align, max(pda)) * 1.18)
    ax_a2.set_xticks([7e7, 1.6e8, 4.05e8, 1.41e9, 7e9, 1.18e10])
    ax_a2.set_xticklabels(["70M", "160M", "405M", "1.4B", "7B", "12B"], fontsize=7.8)
    ax_a2.set_xlabel("Model Parameters (log scale)")
    ax_a2.set_ylabel("Δ_align (5%, rare_tail)")

    # --- Panel B (gs[0,1]): Architecture x Sparsity Phase Split at q = 92.2% ---
    bar_items = pythia_ladder + [
        olmo1_e,
        olmo3_e,
        {"label": "OLMoE\nIntra-E", "zero_nll": olmoe_intra_z, "mean_nll": olmoe_intra_m},
        {"label": "OLMoE\nLayer-W", "zero_nll": olmoe_lw_z, "mean_nll": olmoe_lw_m},
    ]
    x_pos = np.arange(len(bar_items))
    w = 0.36
    y_cap = 11.5

    z_vals = [b["zero_nll"] for b in bar_items]
    m_vals = [b["mean_nll"] for b in bar_items]
    z_plot = [min(v, y_cap) for v in z_vals]

    py_m_nll_min = min(e["mean_nll"] for e in pythia_ladder)
    py_m_nll_max = max(e["mean_nll"] for e in pythia_ladder)

    ax_b.axhspan(0.28, 1.0, color="#FEE2E2", alpha=0.42, zorder=0)
    ax_b.axhline(1.0, color=C_DARK, linestyle="--", lw=1.2, zorder=2)

    ax_b.bar(
        x_pos - w / 2, z_plot, width=w,
        color=[C_VERMILION if v < 1.0 else C_BLUE for v in z_vals],
        edgecolor=C_DARK, linewidth=0.7, alpha=0.88, zorder=3,
        label="Zero-Ablation (Blue >1×, Vermilion <1× Inversion)",
    )
    ax_b.bar(
        x_pos + w / 2, m_vals, width=w,
        color=C_GREEN, edgecolor=C_DARK, linewidth=0.7, alpha=0.88, zorder=3,
        label=f"Mean-Ablation (>1× across Pythia: {py_m_nll_min:.2f}×–{py_m_nll_max:.2f}× NLL)",
    )

    ax_b.axvline(1.5, color=C_VERMILION, linestyle=":", lw=1.3, zorder=2)
    ax_b.axvline(5.5, color="#94A3B8", linestyle="-", lw=0.9, zorder=2)
    ax_b.axvline(7.5, color="#94A3B8", linestyle="-", lw=0.9, zorder=2)

    for i, (zv, mv) in enumerate(zip(z_vals, m_vals)):
        if zv > y_cap:
            bx = x_pos[i] - w / 2
            ax_b.plot([bx - w * 0.45, bx + w * 0.45], [y_cap * 0.70, y_cap * 0.78], color="white", lw=2.3, zorder=5)
            ax_b.plot([bx - w * 0.45, bx + w * 0.45], [y_cap * 0.78, y_cap * 0.86], color="white", lw=2.3, zorder=5)
            ax_b.text(bx, y_cap * 1.10, f"{zv:,.0f}×\n(+{olmoe_lw_nat_pct:.3f}%)", ha="center", va="bottom",
                      fontsize=6.4, fontweight="bold", color=C_BLUE)
        elif zv >= 1.0:
            ax_b.text(x_pos[i] - w * 0.56, zv * 1.08, f"{zv:.2f}×", ha="center", va="bottom",
                      fontsize=6.5, fontweight="bold", color=C_BLUE,
                      bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.82), zorder=5)
        else:
            ax_b.text(x_pos[i] - w / 2, zv * 0.89, f"{zv:.2f}×", ha="center", va="top",
                      fontsize=6.5, fontweight="bold", color=C_VERMILION,
                      bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.88), zorder=5)
        ax_b.text(x_pos[i] + w * 0.58, mv * 1.08, f"{mv:.2f}×", ha="center", va="bottom",
                  fontsize=6.5, fontweight="bold", color="#047857",
                  bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.82), zorder=5)

    ax_b.text(
        1.62, 0.195,
        f"Biased-GELU Zero Inversion (first inverted: N* ≈ {n_star_m:.0f}M)",
        fontsize=6.9, fontweight="bold", color=C_VERMILION, va="bottom",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_VERMILION, alpha=0.95, lw=0.7),
        zorder=6,
    )
    ax_b.text(2.5, 42.0, "Dense GELU (Pythia)", ha="center", fontsize=7.8, fontweight="bold", color=C_DARK)
    ax_b.text(6.5, 42.0, "Dense SwiGLU", ha="center", fontsize=7.8, fontweight="bold", color=C_DARK)
    ax_b.text(8.5, 42.0, "Sparse MoE", ha="center", fontsize=7.8, fontweight="bold", color=C_DARK)

    ax_b.set_yscale("log")
    ax_b.set_ylim(0.17, 68.0)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([b["label"] for b in bar_items], fontsize=7.2)
    ax_b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_b.set_ylabel("Δ% NLL Ratio (Rot / Nat, q = 92.2%)")
    ax_b.set_title("B. Architecture × Sparsity Phase Split (Zero vs. Mean Ablation)", loc="left", pad=7)
    ax_b.legend(loc="upper left", fontsize=7.0, bbox_to_anchor=(0.0, 0.89))

    # --- Panel C (gs[1,0]): E2 Part A Pure-fp32 Single-Layer 3-Domain Evaluation ---
    pa = e2["part_a_three_domain_single_layer"]
    doms = ["D_pre", "D_math", "D_code"]
    dom_labels = ["WikiText\n(D_pre)", "GSM8K\n(D_math)", "MBPP\n(D_code)"]
    dx = np.arange(len(doms))
    bw4 = 0.19

    series_c = [
        ("base", "zero", -1.5 * bw4, C_BLUE, "Base Zero (count)"),
        ("rl_zero_math", "zero", -0.5 * bw4, C_SKY, "RL-Zero Zero (count)"),
        ("base", "cond_mean", 0.5 * bw4, C_VERMILION, "Base Cond-Mean (count)"),
        ("rl_zero_math", "cond_mean", 1.5 * bw4, C_AMBER, "RL-Zero Cond-Mean (count)"),
    ]
    ax_c.axhline(1.0, color=C_DARK, linestyle="--", lw=1.1, zorder=1)

    rl_over_base_ratios = []
    for dom in doms:
        for mode in ["zero", "cond_mean"]:
            b_v = float(pa["base"][dom]["four_layer_mean"][mode]["ratio_of_means_rot_over_nat_kl"]["mean"])
            r_v = float(pa["rl_zero_math"][dom]["four_layer_mean"][mode]["ratio_of_means_rot_over_nat_kl"]["mean"])
            rl_over_base_ratios.append(r_v / b_v)

    for mkey, mode, off, col, lbl in series_c:
        vals, lo, hi = [], [], []
        em_vals, em_lo, em_hi = [], [], []
        for dom in doms:
            flm = pa[mkey][dom]["four_layer_mean"][mode]
            v = float(flm["ratio_of_means_rot_over_nat_kl"]["mean"])
            ci = flm["cluster_bootstrap"]["rot_over_nat_kl_ci95"]
            vals.append(v)
            lo.append(max(0.0, v - float(ci[0])))
            hi.append(max(0.0, float(ci[1]) - v))

            ev = float(flm["ratio_of_means_rot_energy_over_nat_kl"]["mean"])
            eci = flm["cluster_bootstrap"]["rot_energy_over_nat_kl_ci95"]
            em_vals.append(ev)
            em_lo.append(max(0.0, ev - float(eci[0])))
            em_hi.append(max(0.0, float(eci[1]) - ev))

        ax_c.bar(
            dx + off, vals, width=bw4, color=col, edgecolor=C_DARK, lw=0.65, alpha=0.88,
            yerr=[lo, hi], capsize=2.0, error_kw=dict(elinewidth=0.95, ecolor=C_DARK),
            label=lbl, zorder=3,
        )
        # Overlay Energy-Matched diamonds directly at the same bar x-positions
        ax_c.errorbar(
            dx + off, em_vals, yerr=[em_lo, em_hi],
            fmt="D", color=C_DARK, markerfacecolor="white", markeredgecolor=C_DARK,
            markeredgewidth=1.0, markersize=4.6, capsize=1.5, elinewidth=0.8,
            zorder=5,
        )
        for i, v in enumerate(vals):
            ax_c.text(dx[i] + off, v + hi[i] + 0.08, f"{v:.2f}", ha="center", va="bottom",
                      fontsize=6.5, fontweight="bold", color=C_DARK)

    # Annotate D_code EM-cond < 1.0 and L12 reversal dynamically
    dcode_l12_cm = float(pa["base"]["D_code"]["layers_detail"]["12"]["modes"]["cond_mean"]["rot_over_nat_kl"]["mean"])
    dcode_em_b = float(pa["base"]["D_code"]["four_layer_mean"]["cond_mean"]["ratio_of_means_rot_energy_over_nat_kl"]["mean"])
    dcode_em_r = float(pa["rl_zero_math"]["D_code"]["four_layer_mean"]["cond_mean"]["ratio_of_means_rot_energy_over_nat_kl"]["mean"])

    ax_c.annotate(
        f"D_code EM-cond:\n{dcode_em_b:.2f}× / {dcode_em_r:.2f}× (<1×)",
        xy=(2.0 + 1.0 * bw4, dcode_em_b),
        xytext=(2.18, 2.85),
        ha="center",
        fontsize=6.9, fontweight="bold", color=C_VERMILION,
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=0.9, connectionstyle="arc3,rad=-0.10"),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_VERMILION, alpha=0.95, lw=0.7),
        zorder=6,
    )
    ax_c.text(
        0.50, 0.97,
        f"RL/Base = {min(rl_over_base_ratios):.3f}–{max(rl_over_base_ratios):.3f}  |  "
        f"D_code L12 cond_mean reversal: {dcode_l12_cm:.2f}× (4L EM {dcode_em_b:.2f}×)",
        transform=ax_c.transAxes, ha="center", va="top", fontsize=6.8, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.18", fc=C_LIGHT_BG, ec="#94A3B8", lw=0.75),
    )

    em_handle = mlines.Line2D([], [], color=C_DARK, marker="D", mfc="white", ls="none", ms=4.8,
                              label="Energy-Matched RoM (◇)")
    h_c, l_c = ax_c.get_legend_handles_labels()
    ax_c.legend(handles=h_c + [em_handle], loc="upper center", bbox_to_anchor=(0.50, 0.89),
                fontsize=6.3, ncol=3, columnspacing=0.75, handlelength=1.4)

    ax_c.set_ylim(0.0, 6.95)
    ax_c.set_xticks(dx)
    ax_c.set_xticklabels(dom_labels, fontsize=8.0)
    ax_c.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_c.set_ylabel("4-Layer RoM Rot / Nat KL (+ 95% CI)")
    ax_c.set_title("C. E2 Part A: Pure-fp32 Single-Layer 3-Domain Evaluation (48/48 Pass)", loc="left", pad=7)

    # --- Panel D (gs[1,1]): E2 Part B 2x2 Padding Causal Bridge ---
    pb = e2["part_b_padding_factorial_bridge"]["base"]
    f2x2 = pb["factorial_2x2"]
    cells = [
        ("f_cal_real_score_real", "cal: real\nscore: real"),
        ("f_cal_all_score_real", "cal: all\nscore: real"),
        ("f_cal_real_score_all", "cal: real\nscore: all"),
        ("f_cal_all_score_all", "cal: all\nscore: all"),
    ]
    z_2x2, z_lo, z_hi = [], [], []
    c_2x2, c_lo, c_hi = [], [], []
    for ck, _ in cells:
        zm = f2x2[ck]["four_layer_mean"]["zero"]
        cm = f2x2[ck]["four_layer_mean"]["cond_mean"]
        zv = float(zm["ratio_of_means_rot_over_nat_kl"]["mean"])
        zci = zm["cluster_bootstrap"]["rot_over_nat_kl_ci95"]
        cv = float(cm["ratio_of_means_rot_over_nat_kl"]["mean"])
        cci = cm["cluster_bootstrap"]["rot_over_nat_kl_ci95"]
        z_2x2.append(zv); z_lo.append(max(0.0, zv - float(zci[0]))); z_hi.append(max(0.0, float(zci[1]) - zv))
        c_2x2.append(cv); c_lo.append(max(0.0, cv - float(cci[0]))); c_hi.append(max(0.0, float(cci[1]) - cv))

    sim = f2x2["f_cal_all_score_all_4layer_simultaneous"]["modes"]
    sim_z = float(sim["zero"]["rot_over_nat_kl"]["mean"])
    sim_z_ci = sim["zero"]["cluster_bootstrap"]["rot_over_nat_kl_ci95"]
    sim_c = float(sim["cond_mean"]["rot_over_nat_kl"]["mean"])
    sim_c_ci = sim["cond_mean"]["cluster_bootstrap"]["rot_over_nat_kl_ci95"]
    sim_u = float(sim["uncond_mean_v5_diag"]["rot_over_nat_kl"]["mean"])
    sim_u_ci = sim["uncond_mean_v5_diag"]["cluster_bootstrap"]["rot_over_nat_kl_ci95"]

    # Dynamic pad share of native KL on real/all and masking equivalence diff
    pad_frac = float(pb["census"]["eval_pad_frac"])
    kl_rr = float(f2x2["f_cal_real_score_real"]["four_layer_mean"]["zero"]["kl_nat"])
    kl_ra = float(f2x2["f_cal_real_score_all"]["four_layer_mean"]["zero"]["kl_nat"])
    pad_kl_share = 1.0 - ((1.0 - pad_frac) * kl_rr / kl_ra)
    eq_diff_z = float(pb["masking_equivalence"]["arm1_vs_arm1b"]["by_mode"]["zero"]["kl_nat_abs_diff"])

    x_d = np.array([0.0, 1.0, 2.0, 3.0, 4.35])
    bw_d = 0.27
    ax_d.axhline(1.0, color=C_DARK, linestyle="--", lw=1.1, zorder=1)
    ax_d.axvline(3.62, color="#94A3B8", linestyle=":", lw=1.2, zorder=1)
    ax_d.axvspan(1.52, 4.95, color="#FEF2F2", alpha=0.45, zorder=0)

    # First 4 single-layer cells
    ax_d.bar(
        x_d[:4] - bw_d / 2, z_2x2, width=bw_d,
        color=[C_VERMILION if v <= 1.05 else C_BLUE for v in z_2x2],
        edgecolor=C_DARK, lw=0.7, alpha=0.88,
        yerr=[z_lo, z_hi], capsize=2.2, error_kw=dict(elinewidth=0.95, ecolor=C_DARK),
        label="Zero-Ablation (Blue >1×, Vermilion ~1× pad collapse)", zorder=3,
    )
    ax_d.bar(
        x_d[:4] + bw_d / 2, c_2x2, width=bw_d, color=C_GREEN,
        edgecolor=C_DARK, lw=0.7, alpha=0.88,
        yerr=[c_lo, c_hi], capsize=2.2, error_kw=dict(elinewidth=0.95, ecolor=C_DARK),
        label="Cond-Mean Ablation (remains >1.45×)", zorder=3,
    )

    # 5th group: 4L simultaneous (zero, cond_mean, uncond_mean)
    bw_s = 0.23
    ax_d.bar(
        x_d[4] - bw_s, sim_z, width=bw_s, color=C_VERMILION, edgecolor=C_DARK, lw=0.7, alpha=0.88,
        yerr=[[max(0.0, sim_z - float(sim_z_ci[0]))], [max(0.0, float(sim_z_ci[1]) - sim_z)]],
        capsize=2.0, error_kw=dict(elinewidth=0.95, ecolor=C_DARK), zorder=3,
    )
    ax_d.bar(
        x_d[4], sim_c, width=bw_s, color=C_GREEN, edgecolor=C_DARK, lw=0.7, alpha=0.88,
        yerr=[[max(0.0, sim_c - float(sim_c_ci[0]))], [max(0.0, float(sim_c_ci[1]) - sim_c)]],
        capsize=2.0, error_kw=dict(elinewidth=0.95, ecolor=C_DARK), zorder=3,
    )
    ax_d.bar(
        x_d[4] + bw_s, sim_u, width=bw_s, color=C_AMBER, edgecolor=C_DARK, lw=0.7, alpha=0.88,
        yerr=[[max(0.0, sim_u - float(sim_u_ci[0]))], [max(0.0, float(sim_u_ci[1]) - sim_u)]],
        capsize=2.0, error_kw=dict(elinewidth=0.95, ecolor=C_DARK),
        label="Uncond-Mean (4L V5 diag)", zorder=3,
    )

    for i in range(4):
        ax_d.text(x_d[i] - bw_d / 2, z_2x2[i] + z_hi[i] + 0.05, f"{z_2x2[i]:.2f}×", ha="center", va="bottom",
                  fontsize=7.0, fontweight="bold", color=C_VERMILION if z_2x2[i] <= 1.05 else C_BLUE)
        ax_d.text(x_d[i] + bw_d / 2, c_2x2[i] + c_hi[i] + 0.05, f"{c_2x2[i]:.2f}×", ha="center", va="bottom",
                  fontsize=7.0, fontweight="bold", color="#047857")
    ax_d.text(x_d[4] - bw_s, sim_z + (float(sim_z_ci[1]) - sim_z) + 0.05, f"{sim_z:.2f}×",
              ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_VERMILION)
    ax_d.text(x_d[4], sim_c + (float(sim_c_ci[1]) - sim_c) + 0.05, f"{sim_c:.2f}×",
              ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#047857")
    ax_d.text(x_d[4] + bw_s, sim_u + (float(sim_u_ci[1]) - sim_u) + 0.05, f"{sim_u:.2f}×",
              ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#B45309")

    ax_d.text(
        0.98, 0.96,
        f"Scoring pads collapses zero-abl to ~1.0×\n"
        f"(pads carry {pad_kl_share * 100:.0f}% of native KL)\n"
        f"cond_mean stays {min(sim_c, c_2x2[3]):.2f}–{max(c_2x2[2], c_2x2[3]):.2f}×; "
        f"masked == unmasked\non real tokens (diff = {eq_diff_z:.1f})",
        transform=ax_d.transAxes, ha="right", va="top", fontsize=7.0, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERMILION, alpha=0.95, lw=0.75),
    )

    ax_d.set_ylim(0.0, 3.45)
    ax_d.set_xlim(-0.55, 4.92)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([lbl for _, lbl in cells] + ["4L Simul\n(all / all)"], fontsize=7.6)
    ax_d.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}×"))
    ax_d.set_ylabel("Base RoM Rot / Nat KL (+ 95% CI)")
    ax_d.set_title("D. E2 Part B: 2×2 Padding Causal Bridge & 4-Layer Reproduction", loc="left", pad=7)
    ax_d.legend(loc="upper left", fontsize=6.6, ncol=1)

    fig.suptitle(
        "Regularity 2: Architecture × Scale × MoE Phase Structure & E2 Pure-fp32 Domain / Padding Controls",
        fontsize=12.0, fontweight="bold", y=0.985, color=C_DARK,
    )
    return save_fig(fig, "v5_fig2_arch_scale_moe_phase")


# ---------------------------------------------------------------------------
# Figure 3: Regularity 3A — E4 Displacement Cliff, bf16 Nulls, PR & fp32 Fisher
# ---------------------------------------------------------------------------
def make_fig3() -> tuple[Path, Path]:
    e4 = load_json(RES_V52 / "v5_2_e4_bf16_null_and_fp32_fisher.json")
    e4n = load_json(RES_V52 / "v5_2_e4_neuron_level_bf16_null.json")
    trans = e4["part1_c3_hardened"]["transitions"]

    fig = plt.figure(figsize=(17.0, 10.2), dpi=300)
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.02, 1.12],
        height_ratios=[1.02, 1.05],
        wspace=0.28,
        hspace=0.42,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # --- Panel A (gs[0,0]): Cross-Family Exact Geodesic Angular Displacement (E4) ---
    # 100% exact geodesic angles from E4 — zero chordal/geodesic mixing!
    cats_a = ["Stage1→\nBase", "Base→\nSFT", "SFT→\nDPO", "DPO→\nRLVR", "Base→\nRL-Zero"]
    o3_keys_a = [None, "olmo3:base->sft", "olmo3:sft->dpo", "olmo3:dpo->rlvr", "olmo3:base->rl_zero_math"]
    o2_keys_a = ["olmo2:stage1->base", "olmo2:base->sft", "olmo2:sft->dpo", "olmo2:dpo->rlvr", None]

    o3_geo = [float(trans[k]["summary_across_layers"]["d_ang_geodesic_mean"]) if k else np.nan for k in o3_keys_a]
    o2_geo = [float(trans[k]["summary_across_layers"]["d_ang_geodesic_mean"]) if k else np.nan for k in o2_keys_a]

    o3_cliff_dpo = o3_geo[1] / o3_geo[2]
    o3_cliff_rlvr = o3_geo[1] / o3_geo[3]
    o3_cliff_rlz = o3_geo[1] / o3_geo[4]
    o2_cliff_dpo = o2_geo[1] / o2_geo[2]
    o2_cliff_rlvr = o2_geo[1] / o2_geo[3]
    o2_base_rlvr_geo = float(trans["olmo2:base->rlvr"]["summary_across_layers"]["d_ang_geodesic_mean"])

    xa = np.arange(len(cats_a))
    bw_a = 0.35
    valid_o3 = [i for i, v in enumerate(o3_geo) if not np.isnan(v)]
    valid_o2 = [i for i, v in enumerate(o2_geo) if not np.isnan(v)]

    ax_a.bar(
        xa[valid_o3] - bw_a / 2, [o3_geo[i] for i in valid_o3],
        width=bw_a, color=C_BLUE, edgecolor=C_DARK, lw=0.75, alpha=0.88,
        label="OLMo-3-7B (Exact Geodesic)", zorder=3,
    )
    ax_a.bar(
        xa[valid_o2] + bw_a / 2, [o2_geo[i] for i in valid_o2],
        width=bw_a, color=C_VERMILION, edgecolor=C_DARK, lw=0.75, alpha=0.88,
        label="OLMo-2-1124-7B (Exact Geodesic)", zorder=3,
    )
    ax_a.axvline(1.5, color=C_GRAY, linestyle="--", lw=1.1, zorder=2)

    for i in valid_o3:
        v = o3_geo[i]
        fmt = f"{v:.3f}" if v >= 0.01 else f"{v:.5f}"
        ax_a.text(xa[i] - bw_a / 2, v * 1.24, fmt, ha="center", va="bottom",
                  fontsize=6.7, fontweight="bold", color=C_BLUE)
    for i in valid_o2:
        v = o2_geo[i]
        fmt = f"{v:.3f}" if v >= 0.01 else f"{v:.5f}"
        ax_a.text(xa[i] + bw_a / 2, v * 1.24, fmt, ha="center", va="bottom",
                  fontsize=6.7, fontweight="bold", color=C_VERMILION)

    ax_a.text(
        1.60, 0.92,
        f"Post-SFT Cliff ({o2_cliff_dpo:.0f}×–{o3_cliff_dpo:.0f}×):\n"
        f"OLMo-3: {o3_cliff_rlz:.0f}× (RL-Zero), {o3_cliff_rlvr:.0f}× (RLVR), {o3_cliff_dpo:.0f}× (DPO)\n"
        f"OLMo-2: {o2_cliff_dpo:.0f}× (DPO), {o2_cliff_rlvr:.0f}× (RLVR)\n"
        f"(O2 cum. Base→RLVR = {o2_base_rlvr_geo:.4f} rad)",
        fontsize=7.0, fontweight="bold", color=C_DARK, va="top",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERMILION, alpha=0.95, lw=0.75),
    )

    ax_a.set_yscale("log")
    ax_a.set_ylim(1.2e-4, 3.2)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(cats_a, fontsize=8.0)
    ax_a.set_ylabel("Exact Geodesic Angle d_geo (rad)")
    ax_a.set_title("A. Cross-Family Geodesic Angular Displacement Cliff (E4)", loc="left", pad=7)
    ax_a.legend(loc="upper left", fontsize=7.2)

    # --- Panel B (gs[0,1]): E4 Part 1 bf16 Null (Model B) Falsifies Small-Angle R Spikes ---
    # Sorted by decreasing geodesic angle across all 6 BF16->BF16 transitions
    bf16_order = [
        ("olmo3:base->sft", "O3\nBase→SFT"),
        ("olmo3:base->rl_zero_math", "O3\nBase→RLZ"),
        ("olmo2:sft->dpo", "O2\nSFT→DPO"),
        ("olmo3:dpo->rlvr", "O3\nDPO→RLVR"),
        ("olmo3:sft->dpo", "O3\nSFT→DPO"),
        ("olmo2:dpo->rlvr", "O2\nDPO→RLVR"),
    ]
    r_obs = [float(trans[k]["summary_across_layers"]["R_ang_rad_obs_ratio_of_medians"]) for k, _ in bf16_order]
    r_cont = [float(trans[k]["continuous_isotropic_null"]["R_null_ratio_of_medians"]["mean"]) for k, _ in bf16_order]
    r_modb = [float(trans[k]["model_b_per_neuron_bf16_null"]["R_ang_rad_ratio_of_medians"]["mean"]) for k, _ in bf16_order]
    r_modb_lo = [r_modb[i] - float(trans[k]["model_b_per_neuron_bf16_null"]["R_ang_rad_ratio_of_medians"]["min"])
                 for i, (k, _) in enumerate(bf16_order)]
    r_modb_hi = [float(trans[k]["model_b_per_neuron_bf16_null"]["R_ang_rad_ratio_of_medians"]["max"]) - r_modb[i]
                 for i, (k, _) in enumerate(bf16_order)]

    xb = np.arange(len(bf16_order))
    bw_b = 0.27
    ax_b.bar(xb - bw_b, r_obs, width=bw_b, color=C_BLUE, edgecolor=C_DARK, lw=0.7, alpha=0.90,
             label="Observed R_obs (Medians)", zorder=3)
    ax_b.bar(xb, r_cont, width=bw_b, color="#CBD5E1", edgecolor=C_DARK, lw=0.7, alpha=0.92,
             label="Continuous Isotropic Null (~163–168 small-angle)", zorder=3)
    ax_b.bar(xb + bw_b, r_modb, width=bw_b, color=C_VERMILION, edgecolor=C_DARK, lw=0.7, alpha=0.88,
             yerr=[r_modb_lo, r_modb_hi], capsize=2.0, error_kw=dict(elinewidth=0.9, ecolor=C_DARK),
             label="Model B: bf16-Rounded Norm-Matched Null (K=10)", zorder=3)

    ax_b.axvspan(3.52, 5.52, color="#FEF2F2", alpha=0.45, zorder=0)

    for i in range(len(bf16_order)):
        fmt = f"{r_obs[i]:.1f}" if r_obs[i] < 20 else f"{r_obs[i]:.0f}"
        ax_b.text(xb[i] - bw_b, r_obs[i] + 7, fmt, ha="center", va="bottom",
                  fontsize=6.9, fontweight="bold", color=C_BLUE)
        fmt_c = f"{r_cont[i]:.1f}" if r_cont[i] < 20 else f"{r_cont[i]:.0f}"
        ax_b.text(xb[i], r_cont[i] + 7, fmt_c, ha="center", va="bottom",
                  fontsize=6.6, color="#475569")
        fmt_b = f"{r_modb[i]:.1f}" if r_modb[i] < 20 else f"{r_modb[i]:.0f}"
        ax_b.text(xb[i] + bw_b, r_modb[i] + r_modb_hi[i] + 7, fmt_b, ha="center", va="bottom",
                  fontsize=6.9, fontweight="bold", color=C_VERMILION)

    o3_dpo_r = r_obs[4]; o3_dpo_b = r_modb[4]
    o2_rlvr_r = r_obs[5]; o2_rlvr_b = r_modb[5]
    ax_b.text(
        0.02, 0.72,
        f"Small-angle R spikes explained in scale\n"
        f"by bf16 quantization (Model B):\n"
        f"• O3 SFT→DPO: {o3_dpo_r:.1f} vs {o3_dpo_b:.1f} (cont {r_cont[4]:.0f})\n"
        f"• O2 DPO→RLVR: {o2_rlvr_r:.1f} vs {o2_rlvr_b:.1f} (cont {r_cont[5]:.0f})",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=7.0, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERMILION, alpha=0.95, lw=0.75),
    )

    ax_b.set_ylim(0, 565)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in bf16_order], fontsize=7.6)
    ax_b.set_ylabel("Angular / Radial Ratio R (Ratio of Medians)")
    ax_b.set_title("B. E4 Part 1: bf16 Null (Model B) Explains Small-Angle R Spikes", loc="left", pad=7)
    ax_b.legend(loc="upper left", fontsize=6.9, ncol=1)

    # --- Panel C (gs[1,0]): E4 Part 1 Spectral Effective Rank PR_obs vs Model A Null (All 9 Transitions) ---
    pr_specs = [
        ("olmo2:stage1->base", "O2 Stage1→Base [F32]"),
        ("olmo3:base->sft", "O3 Base→SFT [BF16]"),
        ("olmo2:base->rlvr", "O2 Base→RLVR [F32→BF16]"),
        ("olmo2:base->sft", "O2 Base→SFT [F32→BF16]"),
        ("olmo2:dpo->rlvr", "O2 DPO→RLVR [BF16]"),
        ("olmo3:dpo->rlvr", "O3 DPO→RLVR [BF16]"),
        ("olmo3:base->rl_zero_math", "O3 Base→RL-Zero [BF16]"),
        ("olmo2:sft->dpo", "O2 SFT→DPO [BF16]"),
        ("olmo3:sft->dpo", "O3 SFT→DPO [BF16]"),
    ]
    pr_vals = [float(trans[k]["spectral_overall"]["mean_eff_rank_pr"]) for k, _ in pr_specs]
    pr_cols = [
        C_SKY if ("stage1" in k or "base->sft" in k or "base->rlvr" in k)
        else (C_VERMILION if k == "olmo3:sft->dpo" else C_BLUE)
        for k, _ in pr_specs
    ]
    mod_a_prs = [
        float(trans[k]["model_a_global_bf16_null"]["mean_eff_rank_pr"]["mean"])
        for k, _ in pr_specs if trans[k].get("model_a_global_bf16_null")
    ]
    mod_a_mean = float(np.mean(mod_a_prs))

    # Model C r16 inflation across the 5 small-step BF16 transitions + large-step control
    small_bf16_keys = ["olmo2:sft->dpo", "olmo2:dpo->rlvr", "olmo3:sft->dpo", "olmo3:dpo->rlvr", "olmo3:base->rl_zero_math"]
    mc_small = [float(trans[k]["model_c_lowrank_bf16_inflation"]["r16"]["mean_rank_inflation_ratio"]) for k in small_bf16_keys]
    mc_large = float(trans["olmo3:base->sft"]["model_c_lowrank_bf16_inflation"]["r16"]["mean_rank_inflation_ratio"])

    yc = np.arange(len(pr_specs))
    ax_c.barh(yc, pr_vals, height=0.64, color=pr_cols, edgecolor=C_DARK, lw=0.7, alpha=0.88, zorder=3)
    ax_c.axvline(mod_a_mean, color=C_GREEN, linestyle="--", lw=1.6, zorder=4)
    ax_c.text(
        mod_a_mean - 60, 2.5,
        f"Model A bf16 Null\n(~{mod_a_mean:,.0f})",
        ha="right", va="center", fontsize=7.3, fontweight="bold", color=C_GREEN,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_GREEN, alpha=0.94, lw=0.75),
        zorder=5,
    )

    for i, (val, (k, _)) in enumerate(zip(pr_vals, pr_specs)):
        fmt = f"{val:.1f}" if val < 100 else f"{val:,.1f}"
        col_txt = C_VERMILION if k == "olmo3:sft->dpo" else C_DARK
        if val > 2500:
            ax_c.text(val - 45, i, fmt, va="center", ha="right", fontsize=7.2, fontweight="bold", color=C_DARK, zorder=5)
        else:
            ax_c.text(val + 38, i, fmt, va="center", ha="left", fontsize=7.2, fontweight="bold", color=col_txt, zorder=5)

    ax_c.text(
        2910, 8.2,
        f"Model C (re-rounding r=16):\n"
        f"inflates small-step rank {min(mc_small):.1f}×–{max(mc_small):.1f}×\n"
        f"(large-step O3 SFT: {mc_large:.2f}×)\n"
        f"→ PR_obs is a conservative upper\n"
        f"bound on pre-rounding rank",
        ha="right", va="bottom", fontsize=6.9, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec="#94A3B8", alpha=0.95, lw=0.75),
        zorder=5,
    )

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([lbl for _, lbl in pr_specs], fontsize=7.5)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 3420)
    ax_c.set_xlabel("Mean Spectral Effective Rank of ΔW (Participation Ratio, PR)")
    ax_c.set_title("C. E4 Part 1: Observed Effective Rank (PR_obs) vs. Model A bf16 Null", loc="left", pad=7)

    # --- Panel D (gs[1,1]): E4 Part 2 & Neuron-Level bf16 Null (4 fp32 Fisher Estimators) ---
    est_keys = ["F_exact_tok", "F_true_sampled_tok", "F_pos_local_diag", "F_seq_mean"]
    est_labels = ["F_exact_tok\n(Primary)", "F_true_sampled\n(On-Model)", "F_pos_local\n(Diag)", "F_seq_mean\n(Seq-Mean)"]

    rl_gsm = [float(e4n["corpora"]["gsm8k_cot"]["estimators"][e]["layer_macro_means"]["base_to_rl_zero_math"]["obs_macro_spearman"]) for e in est_keys]
    rl_wt = [float(e4n["corpora"]["wikitext"]["estimators"][e]["layer_macro_means"]["base_to_rl_zero_math"]["obs_macro_spearman"]) for e in est_keys]
    sft_gsm = [float(e4n["corpora"]["gsm8k_cot"]["estimators"][e]["layer_macro_means"]["base_to_think_sft"]["obs_macro_spearman"]) for e in est_keys]
    sft_wt = [float(e4n["corpora"]["wikitext"]["estimators"][e]["layer_macro_means"]["base_to_think_sft"]["obs_macro_spearman"]) for e in est_keys]

    rl_gsm_ma_min = [float(e4n["corpora"]["gsm8k_cot"]["estimators"][e]["layer_macro_means"]["base_to_rl_zero_math"]["model_a_null_macro_spearman"]["min"]) for e in est_keys]
    rl_gsm_ma_max = [float(e4n["corpora"]["gsm8k_cot"]["estimators"][e]["layer_macro_means"]["base_to_rl_zero_math"]["model_a_null_macro_spearman"]["max"]) for e in est_keys]
    rl_gsm_dec_obs = [float(e4n["corpora"]["gsm8k_cot"]["estimators"][e]["layer_macro_means"]["base_to_rl_zero_math"]["obs_macro_decile_stratified_spearman"]) for e in est_keys]
    rl_gsm_dec_ma = [float(e4n["corpora"]["gsm8k_cot"]["estimators"][e]["layer_macro_means"]["base_to_rl_zero_math"]["model_a_null_macro_decile_stratified_spearman"]["mean"]) for e in est_keys]

    xd = np.arange(len(est_keys))
    bw_d = 0.19
    ax_d.axhline(0.0, color=C_DARK, lw=1.1, zorder=2)

    ax_d.bar(xd - 1.5 * bw_d, rl_gsm, width=bw_d, color=C_VERMILION, edgecolor=C_DARK, lw=0.65, alpha=0.90,
             label="Base→RL-Zero (GSM8K CoT)", zorder=3)
    ax_d.bar(xd - 0.5 * bw_d, rl_wt, width=bw_d, color=C_SKY, edgecolor=C_DARK, lw=0.65, alpha=0.90,
             label="Base→RL-Zero (WikiText)", zorder=3)
    ax_d.bar(xd + 0.5 * bw_d, sft_wt, width=bw_d, color=C_AMBER, edgecolor=C_DARK, lw=0.65, alpha=0.90,
             label="Base→Think-SFT (WikiText)", zorder=3)
    ax_d.bar(xd + 1.5 * bw_d, sft_gsm, width=bw_d, color=C_BLUE, edgecolor=C_DARK, lw=0.65, alpha=0.90,
             label="Base→Think-SFT (GSM8K CoT)", zorder=3)

    # Overlay Model A K=10 null bands (dark hatched bars) + Decile-stratified diamonds on RL-Zero GSM8K bars
    for i in range(len(est_keys)):
        bx = xd[i] - 1.5 * bw_d
        rect = mpatches.Rectangle(
            (bx - bw_d * 0.52, rl_gsm_ma_min[i]), bw_d * 1.04, rl_gsm_ma_max[i] - rl_gsm_ma_min[i],
            facecolor="#1E293B", edgecolor="#1E293B", alpha=0.82, zorder=5,
            label="Model A K=10 null range (RL GSM8K)" if i == 0 else None,
        )
        ax_d.add_patch(rect)
        ax_d.scatter(
            [bx], [rl_gsm_dec_obs[i]], color=C_GREEN, marker="D", s=34,
            edgecolors="white", linewidths=0.8, zorder=6,
            label="Decile-stratified obs (RL GSM8K)" if i == 0 else None,
        )

    for i in range(len(est_keys)):
        ax_d.text(xd[i] - 1.5 * bw_d, rl_gsm[i] + 0.011, f"{rl_gsm[i]:+.3f}", ha="center", va="bottom",
                  fontsize=6.4, fontweight="bold", color=C_VERMILION)
        y_wt = rl_wt[i] + 0.011 if rl_wt[i] >= 0 else rl_wt[i] - 0.012
        va_wt = "bottom" if rl_wt[i] >= 0 else "top"
        x_wt = xd[i] - 0.35 * bw_d if rl_wt[i] >= 0 else xd[i] - 0.50 * bw_d
        ax_d.text(x_wt, y_wt, f"{rl_wt[i]:+.3f}", ha="center", va=va_wt,
                  fontsize=6.1, fontweight="bold", color="#0284C7")
        ax_d.text(xd[i] + 0.5 * bw_d, sft_wt[i] - 0.012, f"{sft_wt[i]:+.3f}", ha="center", va="top",
                  fontsize=6.1, fontweight="bold", color="#B45309")
        ax_d.text(xd[i] + 1.5 * bw_d, sft_gsm[i] - 0.012, f"{sft_gsm[i]:+.3f}", ha="center", va="top",
                  fontsize=6.4, fontweight="bold", color=C_BLUE)

    ax_d.text(
        0.02, 0.03,
        f"Primary F_exact_tok (GSM8K RL-Zero):\n"
        f"Obs {rl_gsm[0]:+.3f} > Model A [{rl_gsm_ma_min[0]:+.3f}, {rl_gsm_ma_max[0]:+.3f}] (4/4 layers)\n"
        f"Base-norm decile-stratified: {rl_gsm_dec_obs[0]:+.3f} vs {rl_gsm_dec_ma[0]:+.3f}",
        transform=ax_d.transAxes, ha="left", va="bottom", fontsize=6.8, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec="#94A3B8", alpha=0.95, lw=0.75),
    )

    ax_d.set_ylim(-0.49, 0.30)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(est_labels, fontsize=7.6)
    ax_d.set_ylabel("Macro-Layer Spearman ρ(F, ||ΔW||²)")
    ax_d.set_title("D. E4 Part 2: fp32 Fisher Coupling vs. Neuron-Level bf16 Null", loc="left", pad=7)
    ax_d.legend(loc="upper center", fontsize=6.4, ncol=2, columnspacing=0.8)

    fig.suptitle(
        "Regularity 3A: Post-Training Geodesic Displacement Cliff, bf16 Quantization Nulls & fp32 Fisher Coupling (E4)",
        fontsize=12.0, fontweight="bold", y=0.985, color=C_DARK,
    )
    return save_fig(fig, "v5_fig3_posttraining_lifecycle")


# ---------------------------------------------------------------------------
# Figure 4: Regularity 3B — E3 Clean Transplants, SwiGLU Dissection & Phase 3 CoT
# ---------------------------------------------------------------------------
def make_fig4() -> tuple[Path, Path]:
    e3 = load_json(RES_V52 / "v5_2_e3_causal_transplants_clean.json")
    e3b = load_json(RES_V52 / "v5_2_e3_clean_exclusion_and_parity_bridge.json")
    e3m = load_json(RES_V52 / "v5_2_e3_pass1_markdown_sensitivity.json")

    fig = plt.figure(figsize=(17.0, 10.4), dpi=300)
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.08, 1.06],
        height_ratios=[1.05, 1.00],
        wspace=0.38,
        hspace=0.40,
    )
    # Strict (A, B, C, D) reading order: gs[0,0]=A, gs[0,1]=B, gs[1,0]=C, gs[1,1]=D
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # --- Panel A (gs[0,0]): E3 Dose-Response Curve (KL Closure % vs Realized Post-RMSNorm Write RMS) ---
    # CRITICAL Gate 2c Caveat #2: Use Policy 1 globally symmetric exclusion arms from bridge JSON for 92.2%/matched Zone-2!
    def e3_pt(arm: str) -> tuple[float, float, float, float]:
        rms = _get_e3_arm_rms(e3["kl_eval"]["arms"][arm])
        bs = e3["kl_eval"]["bootstrap_summary"][arm]
        cl = float(bs["macro_kl_closure"]) * 100.0
        lo = cl - float(bs["macro_kl_closure_95ci"][0]) * 100.0
        hi = float(bs["macro_kl_closure_95ci"][1]) * 100.0 - cl
        return rms, cl, max(0.0, lo), max(0.0, hi)

    def br_pt(arm: str) -> tuple[float, float, float, float]:
        rms = float(e3b["arms"][arm]["macro_post_rmsnorm_write_rms"])
        bs = e3b["bootstrap_summary"][arm]
        cl = float(bs["macro_kl_closure"]) * 100.0
        lo = cl - float(bs["macro_kl_closure_95ci"][0]) * 100.0
        hi = float(bs["macro_kl_closure_95ci"][1]) * 100.0 - cl
        return rms, cl, max(0.0, lo), max(0.0, hi)

    pts_a = [
        # (key_label, tuple, color, marker, group, text_xy_abs, ha)
        ("Zone 1 (Policy 1)", br_pt("sym_excl__zone1"), C_VERMILION, "D", "Zone 1", (0.036, 48.0), "right"),
        ("Zone 1 (α = 0.5)", e3_pt("zone1_alpha0.5"), C_VERMILION, "d", "Zone 1", (0.021, 31.5), "center"),
        ("Zone 2 All (Policy 1,\nunscaled)", br_pt("sym_excl__zone2_all"), C_BLUE, "s", "Zone 2", (0.075, 39.0), "left"),
        ("Zone 2 Matched\n(Policy 1)", br_pt("sym_excl__zone2_postnorm_matched"), C_BLUE, "o", "Zone 2", (0.058, 25.5), "left"),
        ("Zone 2 Top-Band\n(7.8%)", e3_pt("zone2_sub7.8_top_band"), C_SKY, "^", "Zone 2", (0.056, 15.0), "left"),
        ("Zone 2 Rand (7.8%)", e3_pt("zone2_sub7.8_rand"), C_SKY, "v", "Zone 2", (0.0005, -2.0), "left"),
        ("Random 92.2%\n(Policy 1, s42)", br_pt("sym_excl__random_92.2_s42"), C_GRAY, "P", "Random / Static", (0.084, 74.5), "right"),
        ("Random 7.8%", e3_pt("random_7.8"), C_GRAY, "p", "Random / Static", (0.001, 18.0), "left"),
        ("Static F1 7.8%", e3_pt("static_top7.8_f1"), C_AMBER, "X", "Random / Static", (0.034, 6.2), "left"),
        ("Static Rand 7.8%", e3_pt("static_rand7.8"), C_AMBER, "x", "Random / Static", (0.033, -1.8), "left"),
        ("Full MLP Swap", e3_pt("full_mlp_weight_swap"), C_TEAL, "*", "Full MLP", (0.094, 85.0), "right"),
    ]

    # Reference linear efficiency ray from (0,0) through Full MLP
    fm_rms, fm_cl, _, _ = e3_pt("full_mlp_weight_swap")
    ray_x = np.linspace(0.0, fm_rms * 1.05, 50)
    ax_a.plot(ray_x, (fm_cl / fm_rms) * ray_x, color="#94A3B8", linestyle=":", lw=1.1, zorder=1,
              label="Full-MLP efficiency ray (closure / RMS)")

    for lbl, (rms, cl, lo, hi), col, mk, grp, (tx, ty), ha in pts_a:
        ms = 10.5 if mk == "*" else 6.8
        ax_a.errorbar(
            [rms], [cl], yerr=[[lo], [hi]],
            fmt=mk, color=col, markeredgecolor=C_DARK if mk != "x" else col,
            markeredgewidth=0.75 if mk != "x" else 1.5, markersize=ms,
            capsize=2.0, elinewidth=0.95, zorder=5,
        )
        short_val = f"+{cl:.1f}%"
        ax_a.annotate(
            f"{lbl}: {short_val}",
            xy=(rms, cl), xytext=(tx, ty),
            ha=ha, va="center", fontsize=6.6,
            fontweight="bold" if ("Zone 1" in lbl or "Matched" in lbl or "All" in lbl or "Full MLP" in lbl) else "normal",
            color=C_DARK if col not in (C_VERMILION, C_TEAL) else col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, alpha=0.8),
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.86),
            zorder=6,
        )

    # Vertical matched-write gap highlight between sym_excl__zone1 and sym_excl__zone2_postnorm_matched
    z1_rms, z1_cl, _, _ = br_pt("sym_excl__zone1")
    z2m_rms, z2m_cl, _, _ = br_pt("sym_excl__zone2_postnorm_matched")
    p1_diff_pp = float(e3b["paired_comparisons"]["sym_excl__zone1__vs__sym_excl__zone2_postnorm_matched"]["macro_closure_diff_a_minus_b"]) * 100.0
    p2_diff_pp = float(e3b["paired_comparisons"]["unfiltered__zone1__vs__unfiltered__zone2_postnorm_matched"]["macro_closure_diff_a_minus_b"]) * 100.0

    ax_a.annotate(
        "", xy=(z1_rms, z1_cl - 0.8), xytext=(z2m_rms, z2m_cl + 0.8),
        arrowprops=dict(arrowstyle="<->", color=C_VERMILION, lw=1.6),
        zorder=7,
    )
    ax_a.text(
        0.002, 85.0,
        f"Matched-write gap (RMS ≈ {z1_rms:.3f}):\n"
        f"Zone 1 beats clean Zone 2 by +{p1_diff_pp:.2f} pp\n"
        f"(Policy 2 unfiltered: +{p2_diff_pp:.2f} pp)\n"
        f"Unscaled Zone 2 (+{br_pt('sym_excl__zone2_all')[1]:.1f}%) > Zone 1 (+{z1_cl:.1f}%)",
        fontsize=6.8, fontweight="bold", color=C_DARK, va="top",
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec=C_VERMILION, alpha=0.95, lw=0.75),
    )

    # Half-dose vs top-band callout placed cleanly in open bottom-right whitespace
    z1h_rms, z1h_cl, _, _ = e3_pt("zone1_alpha0.5")
    z2tb_rms, z2tb_cl, _, _ = e3_pt("zone2_sub7.8_top_band")
    ax_a.annotate(
        "", xy=(z1h_rms + 0.001, z1h_cl - 0.6), xytext=(z2tb_rms - 0.001, z2tb_cl + 0.6),
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.2, ls="--"),
        zorder=4,
    )
    ax_a.text(
        0.111, 2.0,
        f"Zone 1 (α=0.5) beats Zone 2 Top-Band\n"
        f"by +{z1h_cl - z2tb_cl:.2f} pp with {(1.0 - z1h_rms / z2tb_rms) * 100:.0f}% LESS write",
        fontsize=6.8, fontweight="bold", color=C_VERMILION, ha="right", va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_VERMILION, alpha=0.95, lw=0.75),
    )

    ax_a.set_xlim(-0.002, 0.114)
    ax_a.set_ylim(-6.5, 90.5)
    ax_a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_a.set_xlabel("Realized Post-RMSNorm Residual Write (Macro RMS)")
    ax_a.set_ylabel("CoT KL Closure Toward RL-Zero-Math (%)")
    ax_a.set_title("A. E3 Dose-Response: KL Closure vs. Post-RMSNorm Write (Clean Policy 1)", loc="left", pad=7)

    # --- Panel B (gs[0,1]): E3 SwiGLU 3-Way Raw vs Matched & Component Overlap ---
    sw_specs = [
        ("gate_only", "Gate Only (Raw)", C_AMBER, True),
        ("up_only", "Up Only (Raw)", C_SKY, True),
        ("down_only", "Down Only (ΔW_down)", C_VERMILION, True),
        ("up_postnorm_matched", "Up (Post-Norm Matched)", C_BLUE, True),
        ("gate_postnorm_matched", "Gate (Post-Norm Matched)", "#D97706", True),
        ("gate_and_down", "Gate + Down", C_GREEN, True),
        ("attn_only", "Attention Only", C_PURPLE, False),
        ("non_mlp_only", "Non-MLP Only\n(Attn+Norm+Emb)", "#7E22CE", False),
        ("full_mlp_weight_swap", "Full MLP Weight Swap", C_TEAL, True),
    ]
    yb = np.arange(len(sw_specs))
    sw_vals, sw_lo, sw_hi, sw_rms = [], [], [], []
    for k, _, _, _ in sw_specs:
        rms, cl, lo, hi = e3_pt(k)
        sw_vals.append(cl); sw_lo.append(lo); sw_hi.append(hi); sw_rms.append(rms)

    ax_b.barh(
        yb, sw_vals, height=0.64, color=[c for _, _, c, _ in sw_specs],
        edgecolor=C_DARK, lw=0.7, alpha=0.88,
        xerr=[sw_lo, sw_hi], capsize=2.0, error_kw=dict(elinewidth=0.95, ecolor=C_DARK),
        zorder=3,
    )
    ax_b.axhline(2.5, color="#CBD5E1", linestyle="-", lw=1.0)
    ax_b.axhline(5.5, color="#CBD5E1", linestyle="-", lw=1.0)

    for i, (val, hi_v, rms_v, (k, _, _, show_rms)) in enumerate(zip(sw_vals, sw_hi, sw_rms, sw_specs)):
        rms_txt = f" (RMS {rms_v:.3f})" if show_rms else ""
        wt = "bold" if k in ("down_only", "gate_postnorm_matched", "up_postnorm_matched", "non_mlp_only", "full_mlp_weight_swap") else "normal"
        ax_b.text(val + hi_v + 1.1, i, f"+{val:.1f}%{rms_txt}", va="center", ha="left",
                  fontsize=7.0, fontweight=wt, color=C_DARK)

    # Dynamic SwiGLU & block-overlap callout (zero banned terms)
    gm_v = e3_pt("gate_postnorm_matched")[1]
    do_v = e3_pt("down_only")[1]
    um_v = e3_pt("up_postnorm_matched")[1]
    gd_ratio = float(e3["kl_eval"]["perturbation_balance_report"]["gate_postnorm_matched_over_down_postnorm_rms_ratio"])
    fm_v = e3_pt("full_mlp_weight_swap")[1]
    nm_v = e3_pt("non_mlp_only")[1]

    ax_b.text(
        0.98, 0.96,
        f"Matched-write SwiGLU:\n"
        f"gate (+{gm_v:.1f}%) similar to down (+{do_v:.1f}%)\n"
        f"(gate write +{(gd_ratio - 1.0) * 100:.1f}%); both beat\n"
        f"up (+{um_v:.1f}%) by +{gm_v - um_v:.1f} pp\n"
        f"full_mlp ({fm_v:.1f}%) + non_mlp ({nm_v:.1f}%) =\n"
        f"overlapping, sub-additive KL closure",
        transform=ax_b.transAxes, ha="right", va="top", fontsize=6.8, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec="#94A3B8", alpha=0.95, lw=0.75),
    )

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([lbl for _, lbl, _, _ in sw_specs], fontsize=7.6)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 114.0)
    ax_b.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_b.set_xlabel("CoT KL Closure Toward RL-Zero-Math (% ± 95% CI)")
    ax_b.set_title("B. E3 SwiGLU 3-Way (Raw vs. Matched) & Block-Level Overlap", loc="left", pad=7)

    # --- Panel C (gs[1,0]): E3 Phase 3 Monotonic CoT Token-Length Elongation (n = 128) ---
    p3_arms = [
        ("base", "Base", C_GRAY),
        ("zone1_top7.8", "Zone 1\n(Top 7.8%)", C_VERMILION),
        ("zone2_all92.2", "Zone 2\n(All 92.2%)", C_BLUE),
        ("non_mlp_only", "Non-MLP\nOnly", C_PURPLE),
        ("full_mlp_weight_swap", "Full MLP\nSwap", C_TEAL),
        ("rl_zero_math", "RL-Zero\nMath", C_AMBER),
    ]
    max_new_tok = int(e3["config"]["max_new_tokens"])
    base_toks = [int(r["n_gen_tokens"]) for r in e3["pass1_eval"]["arms"]["base"]["records"]]
    rng = np.random.default_rng(42)

    xc = np.arange(len(p3_arms))
    ax_c.axhline(max_new_tok, color=C_VERMILION, linestyle="--", lw=1.1, zorder=2)
    ax_c.text(0.02, max_new_tok + 75, f"{max_new_tok:,}-token generation cap", fontsize=7.1,
              fontweight="bold", color=C_VERMILION, va="bottom")

    wilcoxon_ps = []
    tick_labels_c = []
    for i, (ak, lbl, col) in enumerate(p3_arms):
        ad = e3["pass1_eval"]["arms"][ak]
        toks = np.array([int(r["n_gen_tokens"]) for r in ad["records"]], dtype=float)
        if ak != "base":
            _, wp = stats.wilcoxon(toks, base_toks)
            wilcoxon_ps.append(float(wp))
        q10, q25, q50, q75, q90 = np.percentile(toks, [10, 25, 50, 75, 90])
        n_eos = int(ad["summary"]["n_eos"])
        n_tot = int(ad["summary"]["n_total"])
        n_cap = int(ad["summary"]["n_hit_max_new_tokens"])

        # Jittered raw strip points
        jitter = rng.uniform(-0.22, 0.22, size=len(toks))
        ax_c.scatter(np.full_like(toks, i) + jitter, toks, color=col, s=8, alpha=0.20,
                     edgecolors="none", zorder=2)
        # 10th-90th whisker + IQR box + median diamond
        ax_c.plot([i, i], [q10, q90], color=C_DARK, lw=1.1, zorder=3)
        ax_c.plot([i - 0.10, i + 0.10], [q10, q10], color=C_DARK, lw=1.0, zorder=3)
        ax_c.plot([i - 0.10, i + 0.10], [q90, q90], color=C_DARK, lw=1.0, zorder=3)
        box = mpatches.Rectangle((i - 0.24, q25), 0.48, q75 - q25, facecolor=col, edgecolor=C_DARK,
                                 lw=0.9, alpha=0.72, zorder=4)
        ax_c.add_patch(box)
        ax_c.plot([i - 0.24, i + 0.24], [q50, q50], color="white", lw=2.0, zorder=5)
        ax_c.scatter([i], [q50], color=C_DARK, marker="D", s=26, zorder=6)

        ax_c.text(
            i, q75 + 95, f"med {q50:.1f}" if (q50 % 1 != 0) else f"med {q50:.0f}",
            ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#CBD5E1", alpha=0.96, lw=0.5),
            zorder=8,
        )
        tick_labels_c.append(f"{lbl}\nEOS {n_eos}/{n_tot}\n({n_cap} cap)")

    ax_c.text(
        0.02, 0.87,
        f"All 5 transplant/RL arms lengthen CoT\n"
        f"(all Wilcoxon p ≤ {max(wilcoxon_ps):.1e} vs Base;\n"
        f"RL capped: {int(e3['pass1_eval']['arms']['rl_zero_math']['summary']['n_hit_max_new_tokens'])}/{n_tot}; live bf16 masks)",
        transform=ax_c.transAxes, ha="left", va="top", fontsize=6.9, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec="#94A3B8", alpha=0.95, lw=0.75),
    )

    ax_c.set_xlim(-0.55, len(p3_arms) - 0.45)
    ax_c.set_ylim(-60, max_new_tok + 450)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(tick_labels_c, fontsize=7.0)
    ax_c.set_ylabel("Generated CoT Tokens (Median, IQR, 10–90%)")
    ax_c.set_title("C. E3 Phase 3: Monotonic CoT Length Elongation (n = 128)", loc="left", pad=7)

    # --- Panel D (gs[1,1]): E3 Phase 3 Budgeted pass@1 — Frozen Strict vs Markdown-Normalized ---
    md_arms = e3m["modes"]["markdown_line_only"]["test_arms"]
    strict_pct, strict_cnt = [], []
    md_pct, md_cnt = [], []
    eos_lbls = []
    for ak, lbl, _ in p3_arms:
        s = e3["pass1_eval"]["arms"][ak]["summary"]
        m = md_arms[ak]
        n_tot = int(s["n_total"])
        strict_cnt.append(int(s["n_correct"]))
        strict_pct.append(float(s["pass_at_1"]) * 100.0)
        md_cnt.append(int(m["rescored_n_correct"]))
        md_pct.append(float(m["rescored_pass_at_1"]) * 100.0)
        eos_lbls.append(f"{lbl}\nEOS {int(s['n_eos'])}/{n_tot}")

    xd = np.arange(len(p3_arms))
    bw_p = 0.36
    ax_d.bar(xd - bw_p / 2, strict_pct, width=bw_p, color=C_BLUE, edgecolor=C_DARK, lw=0.75, alpha=0.88,
             label="Frozen Strict Parser (Headline)", zorder=3)
    ax_d.bar(xd + bw_p / 2, md_pct, width=bw_p, color=C_GREEN, edgecolor=C_DARK, lw=0.75, alpha=0.88,
             label="Markdown-Normalized Sensitivity (Post-Hoc)", zorder=3)

    for i in range(len(p3_arms)):
        ax_d.text(xd[i] - bw_p * 0.54, strict_pct[i] + 0.7, f"{strict_cnt[i]}\n{strict_pct[i]:.1f}%",
                  ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_BLUE)
        ax_d.text(xd[i] + bw_p * 0.54, md_pct[i] + 0.7, f"{md_cnt[i]}\n{md_pct[i]:.1f}%",
                  ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#047857")

    min_p_strict = min(float(v["exact_mcnemar_p"]) for v in e3["pass1_eval"]["paired_comparisons"].values())
    min_p_md = min(float(v["exact_mcnemar_p"]) for v in e3m["modes"]["markdown_line_only"]["paired_comparisons"].values())

    ax_d.text(
        0.50, 0.96,
        f"8 reported McNemar pairs n.s.: min p = {min_p_strict:.3f} (strict), {min_p_md:.3f} (rescored);\n"
        f"no accuracy ranking claimed (live bf16 masks; n = 128, budget = {max_new_tok:,} tok)",
        transform=ax_d.transAxes, ha="center", va="top", fontsize=6.8, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec="#94A3B8", alpha=0.95, lw=0.75),
    )

    ax_d.set_ylim(58.0, 111.0)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(eos_lbls, fontsize=7.0)
    ax_d.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_d.set_ylabel("Budgeted GSM8K pass@1 (%, count / 128)")
    ax_d.set_title("D. E3 Phase 3 Budgeted pass@1: Frozen Strict vs. Markdown Sensitivity", loc="left", pad=7)
    ax_d.legend(loc="lower center", fontsize=7.2, ncol=2, bbox_to_anchor=(0.5, 0.02))

    fig.suptitle(
        "Regularity 3B: E3 Clean Causal Transplants, Dose-Response Efficiency, SwiGLU Dissection & Phase 3 CoT Elongation",
        fontsize=11.9, fontweight="bold", y=0.985, color=C_DARK,
    )
    return save_fig(fig, "v5_fig4_spectral_and_double_dissoc")


def main() -> None:
    set_pub_style()
    outputs = [
        make_fig1(),
        make_fig2(),
        make_fig3(),
        make_fig4(),
    ]
    print("Generated 4 V5.2 publication figures (300-DPI PNG + vector PDF):")
    for png, pdf in outputs:
        print(f"  - {png} ({png.stat().st_size:,} bytes)")
        print(f"  - {pdf} ({pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
