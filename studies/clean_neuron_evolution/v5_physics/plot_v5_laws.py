"""Generate V5.1 publication figures dynamically from persisted V4, V5, and V5.1 JSON results.

Reads ALL metric values dynamically from:
  - `studies/clean_neuron_evolution/results/v4/*.json`
  - `studies/clean_neuron_evolution/results/v5/{p1,p2,p3}/*.json`
  - `studies/clean_neuron_evolution/results/v5_1/v5_1_c{1,2,3,4}_*.json`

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
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.ticker as mticker
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RES_V4 = ROOT / "results" / "v4"
RES_V5 = ROOT / "results" / "v5"
RES_V51 = ROOT / "results" / "v5_1"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito inspired palette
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
        "font.size": 9.0,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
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


# ---------------------------------------------------------------------------
# Figure 1: Law 1 — Lexical-First Early Symmetry Breaking & Universal Inverted-U
# ---------------------------------------------------------------------------
def make_fig1() -> tuple[Path, Path]:
    p1_dir = RES_V5 / "p1"
    c1 = load_json(RES_V51 / "v5_1_c1_single_layer_law1.json")

    families = [
        ("pythia160m", "Pythia-160M (16 ckpts)", C_SKY, "o", "-"),
        ("pythia6.9b", "Pythia-6.9B (11 ckpts)", C_BLUE, "s", "-"),
        ("olmo2-1b", "OLMo-2-1B (4 ckpts)", C_AMBER, "^", "--"),
        ("olmo3-7b", "OLMo-3-7B (8 ckpts)", C_VERMILION, "D", "-"),
    ]
    step0_x = 4e-4

    fig = plt.figure(figsize=(15.4, 8.2), dpi=300)
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.22, 1.0],
        height_ratios=[1.05, 1.0],
        wspace=0.27,
        hspace=0.40,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, 1])

    # --- Panel A: Universal Inverted-U across 4 Phase 1 models ---
    ax_a.axvspan(0.3, 5.0, color="#FEF3C7", alpha=0.55, zorder=0, label="Cleanliness Peak Window (0.3%–5%)")
    ax_a.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.1, zorder=1)
    ax_a.axvline(7.5e-4, color="#CBD5E1", linestyle="-", linewidth=1.0, zorder=1)

    peak_records: dict[str, dict[str, float]] = {}
    for fam, label, color, marker, ls in families:
        d = load_json(p1_dir / f"{fam}_inception_summary.json")
        tl = d["timeline"]
        ckpts = [pt["ckpt"] for pt in tl]
        xs = _parse_ckpt_progress_pct(fam, ckpts, step0_x=step0_x)
        ys = [float(pt["rot_nat_kl_mean"]) for pt in tl]
        ys_z = [float(pt["rot_nat_kl_zero"]) for pt in tl]

        ax_a.plot(
            xs, ys,
            color=color, marker=marker, linestyle=ls,
            linewidth=2.0, markersize=5.6, markeredgecolor="white", markeredgewidth=0.6,
            label=label, zorder=4,
        )
        i_pk = int(np.argmax(ys))
        peak_records[fam] = {
            "x_pk": xs[i_pk],
            "y_pk": ys[i_pk],
            "y_end": ys[-1],
            "y_z_pk": max(ys_z),
            "drop": ys[i_pk] / ys[-1],
        }

    o3 = peak_records["olmo3-7b"]
    ax_a.annotate(
        f"OLMo-3-7B: {o3['y_pk']:.1f}× ({o3['drop']:.1f}× drop)",
        xy=(o3["x_pk"], o3["y_pk"]),
        xytext=(0.00055, 25.0),
        fontsize=7.8, fontweight="bold", color=C_VERMILION,
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.0, connectionstyle="arc3,rad=-0.08"),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERMILION, alpha=0.95, lw=0.75),
    )

    o2 = peak_records["olmo2-1b"]
    ax_a.annotate(
        f"OLMo-2-1B: {o2['y_pk']:.1f}× mean ({o2['y_z_pk']:.1f}× zero)",
        xy=(o2["x_pk"], o2["y_pk"]),
        xytext=(0.00055, 11.8),
        fontsize=7.8, fontweight="bold", color="#B45309",
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.0, connectionstyle="arc3,rad=0.10"),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_AMBER, alpha=0.95, lw=0.75),
    )

    p69 = peak_records["pythia6.9b"]
    ax_a.annotate(
        f"Pythia-6.9B: {p69['y_pk']:.1f}×",
        xy=(p69["x_pk"], p69["y_pk"]),
        xytext=(0.0012, 6.2),
        fontsize=7.8, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88),
    )

    p160 = peak_records["pythia160m"]
    ax_a.annotate(
        f"Pythia-160M: {p160['y_pk']:.1f}×",
        xy=(p160["x_pk"], p160["y_pk"]),
        xytext=(15.0, 6.6),
        fontsize=7.8, fontweight="bold", color="#0284C7",
        arrowprops=dict(arrowstyle="->", color="#0284C7", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88),
    )

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(step0_x * 0.65, 180.0)
    ax_a.set_ylim(0.92, 42.0)
    ax_a.set_xticks([step0_x, 0.01, 0.1, 1.0, 10.0, 100.0])
    ax_a.set_xticklabels(["step0", "0.01%", "0.1%", "1%", "10%", "100%"])
    ax_a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_a.set_xlabel("Pretraining Progress (log scale; step0 at left)")
    ax_a.set_ylabel("Rot / Nat KL Ratio (Mean-Ablation, q = 92.2%)")
    ax_a.set_title("A. Universal Inverted-U: Early Cleanliness Peak to Late Superposition", loc="left", pad=7)
    # Place legend in upper-right empty quadrant (no curve occlusion)
    ax_a.legend(loc="upper right", fontsize=7.6, ncol=1)

    # --- Panel B: C1 Single-Layer Exact-Fraction-Matched Validation ---
    o3_c1 = c1["models"]["olmo3-7b"]["inverted_u_curve"]
    o2_c1 = c1["models"]["olmo2-1b"]["inverted_u_curve"]
    max_frac_diff = max(
        max(float(r["max_abs_frac_diff"]) for r in o3_c1),
        max(float(r["max_abs_frac_diff"]) for r in o2_c1),
    )

    # Select Init, Peak (by mean/zero), Final stages cleanly
    # OLMo-3-7B: step0, step4000 (mean peak), step28000 (zero peak), final
    o3_mean_vals = [float(r["mean_rot_over_nat_mean"]) for r in o3_c1]
    o3_zero_vals = [float(r["mean_rot_over_nat_zero"]) for r in o3_c1]
    o2_mean_vals = [float(r["mean_rot_over_nat_mean"]) for r in o2_c1]
    o2_zero_vals = [float(r["mean_rot_over_nat_zero"]) for r in o2_c1]

    # Plot grouped bars for Init -> Peak -> Final across both models (Mean & Zero)
    groups = [
        ("OLMo-3-7B\nInit\n(step0)", o3_mean_vals[0], o3_zero_vals[0]),
        ("OLMo-3-7B\nEarly Peak\n(4k / 28k)", max(o3_mean_vals), max(o3_zero_vals)),
        ("OLMo-3-7B\nFinal\n(100%)", o3_mean_vals[-1], o3_zero_vals[-1]),
        ("OLMo-2-1B\nInit\n(0B)", o2_mean_vals[0], o2_zero_vals[0]),
        ("OLMo-2-1B\nEarly Peak\n(21B)", max(o2_mean_vals), max(o2_zero_vals)),
        ("OLMo-2-1B\nFinal\n(100%)", o2_mean_vals[-1], o2_zero_vals[-1]),
    ]
    gx = np.array([0.0, 1.0, 2.0, 3.35, 4.35, 5.35])
    bw = 0.36
    m_v = [g[1] for g in groups]
    z_v = [g[2] for g in groups]

    ax_b.axhline(1.0, color=C_GRAY, linestyle=":", lw=1.0, zorder=1)
    ax_b.axvline(2.675, color="#94A3B8", linestyle="-", lw=0.9, zorder=1)
    ax_b.bar(gx - bw / 2, m_v, width=bw, color=C_BLUE, edgecolor=C_DARK, lw=0.75, alpha=0.88,
             label="Mean-Ablation (Single-Layer)", zorder=3)
    ax_b.bar(gx + bw / 2, z_v, width=bw, color=C_VERMILION, edgecolor=C_DARK, lw=0.75, alpha=0.85,
             label="Zero-Ablation (Single-Layer)", zorder=3)

    for xi, mv, zv in zip(gx, m_v, z_v):
        ax_b.text(xi - bw / 2 - 0.03, mv + 0.42, f"{mv:.2f}×", ha="center", va="bottom",
                  fontsize=7.0, fontweight="bold", color=C_BLUE)
        ax_b.text(xi + bw / 2 + 0.03, zv + 0.42, f"{zv:.2f}×", ha="center", va="bottom",
                  fontsize=7.0, fontweight="bold", color=C_VERMILION)

    ax_b.text(
        0.50, 0.96,
        f"Exact fraction-matched single-layer control (q = 92.2%): max |Δfrac| ≤ {max_frac_diff:.5f}",
        transform=ax_b.transAxes, ha="center", va="top", fontsize=7.6, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec="#94A3B8", lw=0.75),
    )

    ax_b.set_xticks(gx)
    ax_b.set_xticklabels([g[0] for g in groups], fontsize=7.6)
    ax_b.set_ylim(0, max(max(m_v), max(z_v)) * 1.48)
    ax_b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_b.set_ylabel("Single-Layer Rot / Nat KL Ratio")
    ax_b.set_title("B. C1 Single-Layer Exact-Fraction-Matched Validation (Zero Compounding)", loc="left", pad=7)
    ax_b.legend(loc="upper center", fontsize=7.5, ncol=2, bbox_to_anchor=(0.5, 0.86))

    # --- Panel C: OLMo-3-7B SwiGLU Bilinear Alignment |cos(w_g, w_u)| ---
    d_o3 = load_json(p1_dir / "olmo3-7b_inception_summary.json")
    tl_o3 = d_o3["timeline"]
    xs_o3 = _parse_ckpt_progress_pct("olmo3-7b", [pt["ckpt"] for pt in tl_o3], step0_x=step0_x)
    b_rare = [float(pt["swiglu_B_rare"]) for pt in tl_o3]
    b_bulk = [float(pt["swiglu_B_bulk"]) for pt in tl_o3]

    ax_c.plot(xs_o3, b_rare, color=C_VERMILION, marker="D", lw=2.0, ms=5.5,
              markeredgecolor="white", markeredgewidth=0.5, label="Rare Tail (Top 1%)")
    ax_c.plot(xs_o3, b_bulk, color=C_BLUE, marker="o", lw=2.0, ms=5.5, linestyle="--",
              markeredgecolor="white", markeredgewidth=0.5, label="Bulk (Bottom 92.2%)")
    ax_c.fill_between(xs_o3, b_bulk, b_rare, color=C_VERMILION, alpha=0.10)
    ax_c.axvline(7.5e-4, color="#CBD5E1", linestyle="-", linewidth=0.9)

    ax_c.annotate(
        f"step0: {b_rare[0]:.3f}",
        xy=(xs_o3[0], b_rare[0]), xytext=(xs_o3[0] * 4.0, b_rare[0] + 0.025),
        fontsize=7.9, color=C_DARK,
        arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.8),
    )
    ax_c.annotate(
        f"{b_rare[-1]:.3f} ({b_rare[-1]/b_bulk[-1]:.2f}× bulk)",
        xy=(xs_o3[-1], b_rare[-1]), xytext=(1.8, b_rare[-1] + 0.010),
        fontsize=8.0, fontweight="bold", color=C_VERMILION,
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=0.9),
    )
    ax_c.annotate(
        f"{b_bulk[-1]:.3f}",
        xy=(xs_o3[-1], b_bulk[-1]), xytext=(14.0, b_bulk[-1] - 0.028),
        fontsize=8.0, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
    )

    ax_c.set_xscale("log")
    ax_c.set_xlim(step0_x * 0.65, 180.0)
    ax_c.set_ylim(0.0, max(b_rare) * 1.28)
    ax_c.set_xticks([step0_x, 0.01, 0.1, 1.0, 10.0, 100.0])
    ax_c.set_xticklabels(["step0", "0.01%", "0.1%", "1%", "10%", "100%"])
    ax_c.set_xlabel("OLMo-3-7B Pretraining Progress")
    ax_c.set_ylabel("Mean |cos(w_g, w_u)|")
    ax_c.set_title("C. OLMo-3-7B SwiGLU Bilinear Alignment", loc="left", pad=7)
    ax_c.legend(loc="upper left", fontsize=7.8)

    # --- Panel D: Pythia-160M Attention-Frozen Kill-Switch ---
    ks = load_json(p1_dir / "p1_attn_frozen_killswitch.json")
    t_full = ks["arms"]["arm1_full"]["trajectory"]
    t_frz = ks["arms"]["arm2_attn_frozen"]["trajectory"]
    steps_ks = [int(pt["step"]) for pt in t_full]
    y_full = [float(pt["ablation_922"]["mean_ablation"]["rot_over_nat_kl"]) for pt in t_full]
    y_frz = [float(pt["ablation_922"]["mean_ablation"]["rot_over_nat_kl"]) for pt in t_frz]

    ax_d.plot(steps_ks, y_full, color=C_BLUE, marker="o", lw=2.1, ms=5.8,
              markeredgecolor="white", markeredgewidth=0.5, label="Arm 1: Full Training")
    ax_d.plot(steps_ks, y_frz, color=C_GREEN, marker="s", lw=2.1, ms=5.8, linestyle="--",
              markeredgecolor="white", markeredgewidth=0.5, label="Arm 2: Attention Frozen")
    ax_d.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.0)

    retain_pct = (y_frz[-1] / y_full[-1]) * 100.0
    ax_d.annotate(
        f"{y_full[-1]:.2f}×",
        xy=(steps_ks[-1], y_full[-1]), xytext=(steps_ks[-1] - 75, y_full[-1] + 0.42),
        fontsize=8.2, fontweight="bold", color=C_BLUE,
    )
    ax_d.annotate(
        f"{y_frz[-1]:.2f}× ({retain_pct:.0f}% retained)",
        xy=(steps_ks[-1], y_frz[-1]), xytext=(steps_ks[-1] - 205, y_frz[-1] - 1.15),
        fontsize=8.0, fontweight="bold", color=C_GREEN,
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9),
    )
    ax_d.text(
        205, 1.45,
        f"step0: {y_full[0]:.2f}× to step512\nLexical-first symmetry breaking\nwithout attention learning",
        fontsize=7.8, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.26", fc=C_LIGHT_BG, ec="#CBD5E1", lw=0.8),
    )

    ax_d.set_xlim(-20, 565)
    ax_d.set_ylim(0.5, max(y_full) * 1.18)
    ax_d.set_xticks(steps_ks)
    ax_d.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_d.set_xlabel("Training Steps (Pythia-160M from step0)")
    ax_d.set_ylabel("Rot / Nat KL (Mean-Ablation)")
    ax_d.set_title("D. Attention-Frozen Kill-Switch (Lexical-First Proof)", loc="left", pad=7)
    ax_d.legend(loc="upper left", fontsize=7.8)

    fig.suptitle(
        "Law 1: Lexical-First Early Symmetry Breaking and the Universal Inverted-U",
        fontsize=12.4, fontweight="bold", y=0.985, color=C_DARK,
    )
    return save_fig(fig, "v5_fig1_inception_and_inverted_u")


# ---------------------------------------------------------------------------
# Figure 2: Law 2 — Architecture, Scale, and MoE Phase Diagram of Basis Privilege
# ---------------------------------------------------------------------------
def make_fig2() -> tuple[Path, Path]:
    p2_dir = RES_V5 / "p2"
    p1_dir = RES_V5 / "p1"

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
    olmo1_e = p2_entry("OLMo-1\n7B\n(Pre-LN)", p2_olmo1)
    olmo3_e = v4_p1_entry("OLMo-3\n7B\n(Post-N)", v4_o3_qb, v4_o3_sm, p1_o3_fin, "stage1-step71000")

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

    fig = plt.figure(figsize=(15.4, 6.8), dpi=300)
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.0, 1.35],
        height_ratios=[1.0, 1.0],
        wspace=0.25,
        hspace=0.34,
    )
    ax_a1 = fig.add_subplot(gs[0, 0])
    ax_a2 = fig.add_subplot(gs[1, 0], sharex=ax_a1)
    ax_b = fig.add_subplot(gs[:, 1])

    # --- Panel A1: F1_learned (Top 1%) across 2.2 decades ---
    px = [e["n_params"] for e in pythia_ladder]
    pf1 = [e["f1_lr"] for e in pythia_ladder]
    pda = [e["d_align"] for e in pythia_ladder]

    ax_a1.plot(px, pf1, color=C_BLUE, marker="o", lw=2.2, ms=6.4,
               markeredgecolor="white", markeredgewidth=0.6, label="Pythia Scale Ladder (GELU)")
    ax_a1.scatter([olmo1_e["n_params"]], [olmo1_e["f1_lr"]], color=C_AMBER, marker="s", s=65,
                  edgecolors=C_DARK, linewidths=0.7, zorder=5,
                  label=f"OLMo-1-7B Pre-LN SwiGLU ({olmo1_e['f1_lr']:.2f}×)")
    ax_a1.scatter([olmo3_e["n_params"] * 1.07], [olmo3_e["f1_lr"]], color=C_VERMILION, marker="D", s=60,
                  edgecolors=C_DARK, linewidths=0.7, zorder=5,
                  label=f"OLMo-3-7B Post-Norm SwiGLU ({olmo3_e['f1_lr']:.2f}×)")
    ax_a1.scatter([olmoe_nparams * 0.93], [olmoe_f1_intra], color=C_GREEN, marker="^", s=72,
                  edgecolors=C_DARK, linewidths=0.7, zorder=5,
                  label=f"OLMoE-1B-7B Intra-Expert ({olmoe_f1_intra:.2f}×)")
    ax_a1.axhline(1.0, color=C_GRAY, linestyle=":", lw=1.0)

    ax_a1.annotate(f"{pf1[0]:.2f}×", (px[0], pf1[0]), xytext=(px[0] * 1.15, pf1[0] + 0.24),
                   fontsize=8.0, fontweight="bold", color=C_BLUE)
    ax_a1.annotate(f"{pf1[-1]:.2f}×", (px[-1], pf1[-1]), xytext=(px[-1] * 0.45, pf1[-1] + 0.22),
                   fontsize=8.0, fontweight="bold", color=C_BLUE)
    ax_a1.set_xscale("log")
    ax_a1.set_ylim(0.65, max(pf1) * 1.22)
    ax_a1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_a1.set_ylabel("F1_learned (Top 1%)")
    ax_a1.set_title("A. Pure Scale Ladder (2.2 Decades): F1_learned & Δ_align", loc="left", pad=8)
    ax_a1.legend(loc="upper left", fontsize=7.2, ncol=1)
    plt.setp(ax_a1.get_xticklabels(), visible=False)

    # --- Panel A2: Delta_align (5%, rare_tail) across 2.2 decades ---
    ax_a2.plot(px, pda, color=C_BLUE, marker="o", lw=2.2, ms=6.4,
               markeredgecolor="white", markeredgewidth=0.6)
    ax_a2.scatter([olmo1_e["n_params"]], [olmo1_e["d_align"]], color=C_AMBER, marker="s", s=65,
                  edgecolors=C_DARK, linewidths=0.7, zorder=5)
    ax_a2.scatter([olmo3_e["n_params"] * 1.07], [olmo3_e["d_align"]], color=C_VERMILION, marker="D", s=60,
                  edgecolors=C_DARK, linewidths=0.7, zorder=5)
    ax_a2.scatter([olmoe_nparams * 0.93], [olmoe_d_align], color=C_GREEN, marker="^", s=72,
                  edgecolors=C_DARK, linewidths=0.7, zorder=5)

    ax_a2.annotate(f"+{pda[0]:.3f}", (px[0], pda[0]), xytext=(px[0] * 1.12, pda[0] + 0.025),
                   fontsize=8.0, fontweight="bold", color=C_BLUE)
    ax_a2.annotate(f"+{pda[1]:.3f}", (px[1], pda[1]), xytext=(px[1] * 0.92, pda[1] - 0.042),
                   fontsize=7.6, color=C_BLUE)
    ax_a2.annotate(f"+{pda[-1]:.3f}", (px[-1], pda[-1]), xytext=(px[-1] * 0.56, pda[-1] + 0.032),
                   fontsize=8.0, fontweight="bold", color=C_BLUE)
    ax_a2.annotate(
        f"OLMoE: +{olmoe_d_align:.3f}",
        xy=(olmoe_nparams * 0.93, olmoe_d_align), xytext=(0.95e9, olmoe_d_align - 0.014),
        fontsize=7.9, fontweight="bold", color=C_GREEN,
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9),
    )

    ax_a2.set_xscale("log")
    ax_a2.set_xlim(4.5e7, 2.2e10)
    ax_a2.set_ylim(0.04, max(olmoe_d_align, max(pda)) * 1.16)
    ax_a2.set_xticks([7e7, 1.6e8, 4.1e8, 1.4e9, 7e9, 1.2e10])
    ax_a2.set_xticklabels(["70M", "160M", "410M", "1.4B", "7B", "12B"])
    ax_a2.set_xlabel("Model Parameters (log scale)")
    ax_a2.set_ylabel("Δ_align (5% ckpt, rare_tail)")

    # --- Panel B: Architecture x Sparsity Phase Split at q = 92.2% ---
    bar_items = pythia_ladder + [
        olmo1_e,
        olmo3_e,
        {"label": "OLMoE\nIntra-Exp", "zero_nll": olmoe_intra_z, "mean_nll": olmoe_intra_m},
        {"label": "OLMoE\nLayer-W", "zero_nll": olmoe_lw_z, "mean_nll": olmoe_lw_m},
    ]
    n_bars = len(bar_items)
    x_pos = np.arange(n_bars)
    w = 0.36
    y_cap = 11.5

    z_vals = [b["zero_nll"] for b in bar_items]
    m_vals = [b["mean_nll"] for b in bar_items]
    z_plot = [min(v, y_cap) for v in z_vals]

    py_m_nll_min = min(e["mean_nll"] for e in pythia_ladder)
    py_m_nll_max = max(e["mean_nll"] for e in pythia_ladder)
    py_m_kl_min = min(e["mean_kl"] for e in pythia_ladder)
    py_m_kl_max = max(e["mean_kl"] for e in pythia_ladder)

    ax_b.axhspan(0.32, 1.0, color="#FEE2E2", alpha=0.42, zorder=0)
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
        label=f"Mean-Ablation (Universal >1× Flip: {py_m_nll_min:.2f}×–{py_m_nll_max:.2f}× NLL, {py_m_kl_min:.2f}×–{py_m_kl_max:.2f}× KL)",
    )

    ax_b.axvline(1.5, color=C_VERMILION, linestyle=":", lw=1.3, zorder=2)
    ax_b.axvline(5.5, color="#94A3B8", linestyle="-", lw=0.9, zorder=2)
    ax_b.axvline(7.5, color="#94A3B8", linestyle="-", lw=0.9, zorder=2)

    for i, (zv, mv) in enumerate(zip(z_vals, m_vals)):
        if zv > y_cap:
            bx = x_pos[i] - w / 2
            ax_b.plot([bx - w * 0.45, bx + w * 0.45], [y_cap * 0.72, y_cap * 0.80],
                      color="white", lw=2.5, zorder=5)
            ax_b.plot([bx - w * 0.45, bx + w * 0.45], [y_cap * 0.78, y_cap * 0.86],
                      color="white", lw=2.5, zorder=5)
            ax_b.text(bx, y_cap * 1.08, f"{zv:,.0f}×\n(+{olmoe_lw_nat_pct:.3f}% nat)", ha="center", va="bottom",
                      fontsize=7.0, fontweight="bold", color=C_BLUE)
        else:
            if zv >= 1.0:
                ax_b.text(x_pos[i] - w / 2, zv * 1.06, f"{zv:.2f}×", ha="center", va="bottom",
                          fontsize=7.2, fontweight="bold", color=C_BLUE)
            else:
                ax_b.text(x_pos[i] - w / 2, zv * 0.90, f"{zv:.2f}×", ha="center", va="top",
                          fontsize=7.0, fontweight="bold", color=C_VERMILION,
                          bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.86),
                          zorder=5)
        ax_b.text(x_pos[i] + w / 2, mv * 1.06, f"{mv:.2f}×", ha="center", va="bottom",
                  fontsize=7.2, fontweight="bold", color="#047857")

    ax_b.text(
        1.62, 0.305, "Zero-Ablation\nInversion (N* ≈ 410M)",
        fontsize=7.4, fontweight="bold", color=C_VERMILION, va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_VERMILION, alpha=0.92, lw=0.7),
        zorder=6,
    )
    ax_b.text(2.5, 31.0, "Dense GELU (Pythia Scale Ladder)", ha="center", fontsize=8.1,
              fontweight="bold", color=C_DARK)
    ax_b.text(6.5, 31.0, "Dense SwiGLU", ha="center", fontsize=8.1, fontweight="bold", color=C_DARK)
    ax_b.text(8.5, 31.0, "Sparse MoE", ha="center", fontsize=8.1, fontweight="bold", color=C_DARK)

    ax_b.set_yscale("log")
    ax_b.set_ylim(0.27, 45.0)
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels([b["label"] for b in bar_items], fontsize=7.5)
    ax_b.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}×"))
    ax_b.set_ylabel("Δ% NLL Ratio (Rotated / Native) at q = 92.2% (log scale)")
    ax_b.set_title("B. Architecture × Sparsity Phase Split: Zero vs. Mean Ablation (q = 92.2%)", loc="left", pad=8)
    ax_b.legend(loc="upper left", fontsize=7.4, bbox_to_anchor=(0.0, 0.89))

    fig.suptitle(
        "Law 2: Architecture, Scale, and MoE Phase Diagram of Basis Privilege",
        fontsize=12.4, fontweight="bold", y=0.985, color=C_DARK,
    )
    return save_fig(fig, "v5_fig2_arch_scale_moe_phase")


# ---------------------------------------------------------------------------
# Figure 3: Law 3A — Post-Training Step-Size Cliff, Pythagorean Null & Replication
# ---------------------------------------------------------------------------
def make_fig3() -> tuple[Path, Path]:
    atlas = load_json(RES_V5 / "p3" / "p3_olmo3-7b_atlas_summary.json")
    c3 = load_json(RES_V51 / "v5_1_c3_olmo2_posttrain_replication.json")
    c2 = load_json(RES_V51 / "v5_1_c2_clean_domain_and_gsm8k.json")

    stages_order = ["stage1", "stage2", "base", "sft", "dpo", "rlvr", "rl_zero_math"]
    stage_labels = ["Stage 1\n(Pretrain)", "Stage 2\n(Dolmino)", "Base\n(LongCtx)",
                    "Think-\nSFT", "Think-\nDPO", "Think\n(RLVR)", "RL-Zero\nMath"]

    # Extract OLMo-3-7B per-stage Jaccard & F1
    jaccards, f1_means = [], []
    for st in stages_order:
        sd = atlas["stages"][st]
        dpre = sd["corpora"]["D_pre"]
        lkeys = [k for k in dpre["layers"].keys() if k.isdigit()]
        jaccards.append(float(np.mean([dpre["layers"][l]["jaccard_stage1_top1pct_mean"] for l in lkeys])))
        f1_means.append(float(np.mean([dpre["layers"][l]["f1_top1pct_mean"] for l in lkeys])))

    # Extract OLMo-3-7B d_ang per transition
    o3_trans_specs = [
        ("stage2", "stage1->stage2"),
        ("base", "stage2->base"),
        ("sft", "base->sft"),
        ("dpo", "sft->dpo"),
        ("rlvr", "dpo->rlvr"),
        ("rl_zero_math", "base->rl_zero_math"),
    ]
    o3_dang = {}
    for st, tname in o3_trans_specs:
        td = atlas["stages"][st]["transitions"][tname]
        lkeys = [k for k in td.keys() if k.isdigit()]
        o3_dang[tname] = float(np.mean([td[l]["mean_d_ang"] for l in lkeys]))

    # Extract OLMo-2-1124-7B (C3) d_ang and R_obs/R_null
    o2_dang = {
        tk: float(c3["transitions"][tk]["summary_across_layers"]["d_ang_chordal_mean"])
        for tk in ["stage1->base", "base->sft", "sft->dpo", "dpo->rlvr"]
    }
    o2_r_ratio = {
        tk: float(c3["transitions"][tk]["summary_across_layers"]["R_obs_over_R_null_ratio_of_medians"])
        for tk in ["stage1->base", "base->sft", "sft->dpo", "dpo->rlvr"]
    }
    o3_r_ratio = {
        row["transition"]: float(row["R_obs_over_R_null_ratio_of_medians"])
        for row in c3["olmo3_reference_isotropic_nulls"]
    }

    o3_cliff_min = o3_dang["base->sft"] / o3_dang["base->rl_zero_math"]
    o3_cliff_max = o3_dang["base->sft"] / o3_dang["sft->dpo"]
    o2_cliff_dpo = float(c3["gates"]["step_size_cliff_sft_over_dpo"])
    o2_cliff_rlvr = float(c3["gates"]["step_size_cliff_sft_over_rlvr"])

    fig = plt.figure(figsize=(15.6, 8.0), dpi=300)
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.12, 1.12],
        height_ratios=[1.0, 1.0],
        wspace=0.28,
        hspace=0.44,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[0, 1])
    ax_d = fig.add_subplot(gs[1, 1])

    # --- Panel A: Cross-Family Angular Step-Size Cliff (OLMo-3-7B vs OLMo-2-1124-7B) ---
    cats = ["Pretrain\nStage", "Base→\nSFT", "SFT→\nDPO", "DPO→\nRLVR", "Base→\nRL-Zero"]
    o3_vals = [o3_dang["stage1->stage2"], o3_dang["base->sft"], o3_dang["sft->dpo"],
               o3_dang["dpo->rlvr"], o3_dang["base->rl_zero_math"]]
    o2_vals = [o2_dang["stage1->base"], o2_dang["base->sft"], o2_dang["sft->dpo"],
               o2_dang["dpo->rlvr"], np.nan]

    cx = np.arange(len(cats))
    bw = 0.36
    ax_a.bar(cx - bw / 2, o3_vals, width=bw, color=C_BLUE, edgecolor=C_DARK, lw=0.75, alpha=0.88,
             label="OLMo-3-7B (Post-Norm)", zorder=3)
    valid_o2 = [i for i, v in enumerate(o2_vals) if not np.isnan(v)]
    ax_a.bar(cx[valid_o2] + bw / 2, [o2_vals[i] for i in valid_o2], width=bw, color=C_VERMILION,
             edgecolor=C_DARK, lw=0.75, alpha=0.88, label="OLMo-2-1124-7B (C3 Replication)", zorder=3)

    ax_a.axvline(1.5, color=C_GRAY, linestyle="--", lw=1.1, zorder=2)
    ax_a.text(
        1.58, 1.45,
        f"KL-Reg Cliff:\nOLMo-3: {o3_cliff_min:.0f}×–{o3_cliff_max:.0f}×\nOLMo-2: {o2_cliff_dpo:.1f}×–{o2_cliff_rlvr:.1f}×",
        fontsize=7.6, fontweight="bold", color=C_VERMILION, va="top",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERMILION, alpha=0.92, lw=0.7),
    )

    for i, v in enumerate(o3_vals):
        fmt = f"{v:.3f}" if v >= 0.01 else f"{v:.4f}"
        ax_a.text(cx[i] - bw / 2, v * 1.25, fmt, ha="center", va="bottom",
                  fontsize=6.9, fontweight="bold", color=C_BLUE)
    for i in valid_o2:
        v = o2_vals[i]
        fmt = f"{v:.3f}" if v >= 0.01 else f"{v:.4f}"
        ax_a.text(cx[i] + bw / 2, v * 1.25, fmt, ha="center", va="bottom",
                  fontsize=6.9, fontweight="bold", color=C_VERMILION)

    ax_a.set_yscale("log")
    ax_a.set_ylim(2e-4, 3.2)
    ax_a.set_xticks(cx)
    ax_a.set_xticklabels(cats, fontsize=8.0)
    ax_a.set_ylabel("Angular Step Size d_ang (rad)")
    ax_a.set_title("A. Cross-Family Angular Step-Size Cliff (OLMo-3 & OLMo-2)", loc="left", pad=7)
    ax_a.legend(loc="lower left", fontsize=7.5)

    # --- Panel B: OLMo-3-7B Identity & Selectivity — BROKEN LINE for RL-Zero Math ---
    sx_main = np.arange(6)  # stage1..rlvr
    sx_rlz = 6              # rl_zero_math (branches from Base at x=2)

    l1 = ax_b.plot(sx_main, jaccards[:6], color=C_BLUE, marker="o", lw=2.2, ms=6.0,
                   markeredgecolor="white", markeredgewidth=0.5, label="Stage-1 Jaccard (Main Lineage)")
    # Dashed branch directly from Base (x=2) to RL-Zero Math (x=6) — NO line from Think (x=5) to RL-Zero (x=6)
    ax_b.plot([2, sx_rlz], [jaccards[2], jaccards[6]], color=C_PURPLE, linestyle=":", lw=2.0, zorder=3)
    ax_b.scatter([sx_rlz], [jaccards[6]], color=C_PURPLE, marker="D", s=56,
                 edgecolors="white", linewidths=0.7, zorder=5, label="RL-Zero Math (Branches from Base)")

    ax_b.set_ylim(0.0, 1.18)
    ax_b.set_ylabel("Jaccard vs. Stage 1", color=C_BLUE)
    ax_b.tick_params(axis="y", labelcolor=C_BLUE)
    ax_b.axvline(2.5, color=C_GRAY, linestyle="--", lw=1.0)
    ax_b.axvline(5.5, color="#CBD5E1", linestyle="-", lw=1.1)

    ax_b_r = ax_b.twinx()
    ax_b_r.spines["top"].set_visible(False)
    ax_b_r.spines["right"].set_color(C_VERMILION)
    ax_b_r.grid(False)
    l2 = ax_b_r.plot(sx_main, f1_means[:6], color=C_VERMILION, marker="s", lw=1.9, ms=5.5, linestyle="--",
                     markeredgecolor="white", markeredgewidth=0.5, label="Mean F1 (Top 1%)")
    ax_b_r.plot([2, sx_rlz], [f1_means[2], f1_means[6]], color=C_VERMILION, linestyle=":", lw=1.6, alpha=0.8)
    ax_b_r.scatter([sx_rlz], [f1_means[6]], color=C_VERMILION, marker="D", s=48,
                   edgecolors="white", linewidths=0.6, zorder=5)
    ax_b_r.set_ylim(34.0, 47.0)
    ax_b_r.set_ylabel("Top-1% Selectivity F1", color=C_VERMILION)
    ax_b_r.tick_params(axis="y", labelcolor=C_VERMILION)

    ax_b.annotate(
        f"Frozen skeleton:\nJ = {min(jaccards[3:]):.3f}–{max(jaccards[3:]):.3f}",
        xy=(4, jaccards[4]), xytext=(2.75, 0.44),
        fontsize=7.6, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_BLUE, alpha=0.94, lw=0.7),
    )
    ax_b.annotate(
        "Branches from Base\n(not Think-RLVR)",
        xy=(sx_rlz, jaccards[6]), xytext=(4.35, 1.01),
        fontsize=7.3, fontweight="bold", color=C_PURPLE,
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_PURPLE, alpha=0.92, lw=0.7),
    )

    h_rlz = mlines.Line2D([], [], color=C_PURPLE, marker="D", ls=":", ms=5.5, label="RL-Zero Branch (from Base)")
    lines = l1 + l2 + [h_rlz]
    ax_b.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=7.2)
    ax_b.set_xticks(np.arange(len(stages_order)))
    ax_b.set_xticklabels(stage_labels, fontsize=7.5)
    ax_b.set_title("B. OLMo-3-7B Neuron Identity (Jaccard) & F1 (True Lineage Topology)", loc="left", pad=7)

    # --- Panel C: Pythagorean Isotropic Null (R_obs / R_isotropic_null) ---
    r_cats = ["Pretrain\nStage", "Base→\nSFT", "SFT→\nDPO", "DPO→\nRLVR", "Base→\nRL-Zero"]
    o3_r = [o3_r_ratio["stage1->stage2"], o3_r_ratio["base->sft"], o3_r_ratio["sft->dpo"],
            o3_r_ratio["dpo->rlvr"], o3_r_ratio["base->rl_zero_math"]]
    o2_r = [o2_r_ratio["stage1->base"], o2_r_ratio["base->sft"], o2_r_ratio["sft->dpo"],
            o2_r_ratio["dpo->rlvr"], np.nan]

    rx = np.arange(len(r_cats))
    ax_c.axhspan(0.5, 1.5, color="#DCFCE7", alpha=0.45, zorder=0, label="Pythagorean Null Band (0.5–1.5×)")
    ax_c.axhline(1.0, color=C_GREEN, linestyle="--", lw=1.3, zorder=2, label="Isotropic Pythagorean Null (= 1.0)")

    ax_c.bar(rx - bw / 2, o3_r, width=bw, color=C_BLUE, edgecolor=C_DARK, lw=0.75, alpha=0.88,
             label="OLMo-3-7B", zorder=3)
    valid_o2r = [i for i, v in enumerate(o2_r) if not np.isnan(v)]
    ax_c.bar(rx[valid_o2r] + bw / 2, [o2_r[i] for i in valid_o2r], width=bw, color=C_VERMILION,
             edgecolor=C_DARK, lw=0.75, alpha=0.88, label="OLMo-2-1124-7B (C3)", zorder=3)

    for i, v in enumerate(o3_r):
        ax_c.text(rx[i] - bw / 2, v + 0.07, f"{v:.2f}×", ha="center", va="bottom",
                  fontsize=7.3, fontweight="bold", color=C_BLUE)
    for i in valid_o2r:
        v = o2_r[i]
        ax_c.text(rx[i] + bw / 2, v + 0.07, f"{v:.2f}×", ha="center", va="bottom",
                  fontsize=7.3, fontweight="bold", color=C_VERMILION)

    ax_c.set_ylim(0.0, max(max(o3_r), np.nanmax(o2_r)) * 1.38)
    ax_c.set_xticks(rx)
    ax_c.set_xticklabels(r_cats, fontsize=8.0)
    ax_c.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}×"))
    ax_c.set_ylabel("R_obs / R_isotropic_null (Medians)")
    ax_c.set_title("C. Pythagorean Null Test: Angular Dominance Is High-Dim Geometry", loc="left", pad=7)
    ax_c.legend(loc="upper left", fontsize=7.3, ncol=2)

    # --- Panel D: C2 Part A — Clean Unpadded 3-Domain Basis-Privilege Invariance ---
    c2a = c2["part_a_clean_3domain"]["models"]
    dom_keys = ["D_pre", "D_math", "D_code"]
    dom_labels = ["WikiText\n(D_pre, 0 pad)", "GSM8K\n(D_math, 0 pad)", "MBPP\n(D_code, 0 pad)"]

    base_z = [float(c2a["base"]["domains"][k]["zero"]["rot_over_nat_kl"]) for k in dom_keys]
    base_m = [float(c2a["base"]["domains"][k]["mean"]["rot_over_nat_kl"]) for k in dom_keys]
    rlz_z = [float(c2a["rl_zero_math"]["domains"][k]["zero"]["rot_over_nat_kl"]) for k in dom_keys]
    rlz_m = [float(c2a["rl_zero_math"]["domains"][k]["mean"]["rot_over_nat_kl"]) for k in dom_keys]

    dx = np.arange(len(dom_keys))
    bw4 = 0.19
    ax_d.axhline(1.0, color=C_DARK, linestyle="--", lw=1.0, zorder=1)

    ax_d.bar(dx - 1.5 * bw4, base_z, width=bw4, color=C_SKY, edgecolor=C_DARK, lw=0.65, label="Base (Zero-Abl)", zorder=3)
    ax_d.bar(dx - 0.5 * bw4, base_m, width=bw4, color=C_BLUE, edgecolor=C_DARK, lw=0.65, label="Base (Mean-Abl)", zorder=3)
    ax_d.bar(dx + 0.5 * bw4, rlz_z, width=bw4, color=C_AMBER, edgecolor=C_DARK, lw=0.65, label="RL-Zero (Zero-Abl)", zorder=3)
    ax_d.bar(dx + 1.5 * bw4, rlz_m, width=bw4, color=C_VERMILION, edgecolor=C_DARK, lw=0.65, label="RL-Zero (Mean-Abl)", zorder=3)

    for i in range(len(dom_keys)):
        for off, val, col in [
            (-1.5 * bw4, base_z[i], "#0284C7"),
            (-0.5 * bw4, base_m[i], C_BLUE),
            (0.5 * bw4, rlz_z[i], "#B45309"),
            (1.5 * bw4, rlz_m[i], C_VERMILION),
        ]:
            ax_d.text(dx[i] + off, val + 0.03, f"{val:.2f}", ha="center", va="bottom",
                      fontsize=6.9, fontweight="bold", color=col)

    all_c2a = base_z + base_m + rlz_z + rlz_m
    ax_d.text(
        0.50, 0.94,
        f"Unpadded 3-domain invariance ({min(all_c2a):.2f}×–{max(all_c2a):.2f}× across Base & RL-Zero-Math)",
        transform=ax_d.transAxes, ha="center", va="top", fontsize=7.6, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec="#94A3B8", lw=0.75),
    )

    ax_d.set_ylim(0.0, 2.55)
    ax_d.set_xticks(dx)
    ax_d.set_xticklabels(dom_labels, fontsize=8.0)
    ax_d.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}×"))
    ax_d.set_ylabel("Rot / Nat KL Ratio (q = 92.2%)")
    ax_d.set_title("D. C2 Part A: Unpadded 3-Domain Basis-Privilege Invariance", loc="left", pad=7)
    ax_d.legend(loc="lower center", fontsize=7.2, ncol=2, bbox_to_anchor=(0.5, 0.02))

    fig.suptitle(
        "Law 3A: Post-Training Step-Size Cliff, Pythagorean Null, and Cross-Family Replication",
        fontsize=12.2, fontweight="bold", y=0.985, color=C_DARK,
    )
    return save_fig(fig, "v5_fig3_posttraining_lifecycle")


# ---------------------------------------------------------------------------
# Figure 4: Law 3B — Spectral Rank Compression, Delocalization & Causal Leverage
# ---------------------------------------------------------------------------
def make_fig4() -> tuple[Path, Path]:
    deloc = load_json(RES_V5 / "p3" / "olmo3-7b" / "spectral_regate" / "shard_delocalization.json")
    c2 = load_json(RES_V51 / "v5_1_c2_clean_domain_and_gsm8k.json")
    c3 = load_json(RES_V51 / "v5_1_c3_olmo2_posttrain_replication.json")
    c4 = load_json(RES_V51 / "v5_1_c4_empirical_fisher.json")

    fig = plt.figure(figsize=(15.6, 8.2), dpi=300)
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.08, 1.12],
        height_ratios=[1.05, 1.0],
        wspace=0.30,
        hspace=0.42,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[1, 0])

    # --- Panel A: Effective Rank (PR) vs Median Excess Kurtosis colored by Layer Depth ---
    layer_colors = {"4": C_BLUE, "12": C_VERMILION, "20": C_AMBER, "28": C_PURPLE}
    layer_labels = {"4": "L4 (Early)", "12": "L12 (Mid)", "20": "L20 (Mid-Late)", "28": "L28 (Late)"}

    # OLMo-3-7B RLVR-Think & RL-Zero-Math (circles) + OLMo-2-1124-7B SFT->DPO & DPO->RLVR (triangles)
    for l_str in ["4", "12", "20", "28"]:
        col = layer_colors[l_str]
        # OLMo-3 RLVR-Think & RL-Zero-Math
        o3_prs, o3_ks = [], []
        for tk in ["rlvr_think", "rl_zero_math"]:
            ld = deloc["transitions"][tk][l_str]
            for proj in ["gate_proj", "up_proj", "down_proj"]:
                o3_prs.append(float(ld[proj]["eff_rank_pr"]))
                o3_ks.append(float(ld[proj]["median_excess_kurtosis"]))
        ax_a.scatter(o3_prs, o3_ks, color=col, marker="o", s=46, alpha=0.85,
                     edgecolors=C_DARK, linewidths=0.6, zorder=4)

        # OLMo-2 SFT->DPO & DPO->RLVR (C3)
        o2_prs, o2_ks = [], []
        for tk in ["sft->dpo", "dpo->rlvr"]:
            projs = c3["transitions"][tk]["spectral_by_layer"][f"L{l_str}"]["projections"]
            for proj in ["gate_proj", "up_proj", "down_proj"]:
                o2_prs.append(float(projs[proj]["eff_rank_pr"]))
                o2_ks.append(float(projs[proj]["median_excess_kurtosis"]))
        ax_a.scatter(o2_prs, o2_ks, color=col, marker="^", s=54, alpha=0.90,
                     edgecolors=C_DARK, linewidths=0.6, zorder=5)

    # Also plot faint Stage2/SFT high-rank reference band (mean PR)
    o3_s2_pr = float(np.mean([
        deloc["transitions"]["stage2"][l][p]["eff_rank_pr"]
        for l in ["4", "12", "20", "28"] for p in ["gate_proj", "up_proj", "down_proj"]
    ]))
    o2_s2_pr = float(c3["transitions"]["stage1->base"]["spectral_overall"]["mean_eff_rank_pr"])
    ax_a.axvline(o3_s2_pr, color=C_GRAY, linestyle=":", lw=1.1, zorder=1)
    ax_a.text(o3_s2_pr - 55, 18.0, f"Pretrain PR\n(~{o3_s2_pr:,.0f} / {o2_s2_pr:,.0f})",
              ha="right", va="center", fontsize=7.3, color=C_GRAY)

    # Highlight L28 up_proj outlier dynamically
    l28_up = c3["transitions"]["dpo->rlvr"]["spectral_by_layer"]["L28"]["projections"]["up_proj"]
    ax_a.annotate(
        f"OLMo-2 L28 up_proj outlier\n(PR = {l28_up['eff_rank_pr']:.0f}, κ = {l28_up['median_excess_kurtosis']:.1f})",
        xy=(float(l28_up["eff_rank_pr"]), float(l28_up["median_excess_kurtosis"])),
        xytext=(620, 48.0),
        fontsize=7.5, fontweight="bold", color=C_PURPLE,
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.0, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_PURPLE, alpha=0.94, lw=0.75),
    )

    # Highlight mid-layer rank collapse (L12/L20)
    l12_dpo_down = c3["transitions"]["sft->dpo"]["spectral_by_layer"]["L12"]["projections"]["down_proj"]
    ax_a.annotate(
        f"Mid-layer rank collapse\n(L12/L20 down to PR = {l12_dpo_down['eff_rank_pr']:.0f})",
        xy=(float(l12_dpo_down["eff_rank_pr"]), float(l12_dpo_down["median_excess_kurtosis"])),
        xytext=(240, 12.5),
        fontsize=7.5, fontweight="bold", color=C_VERMILION,
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.0, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_VERMILION, alpha=0.94, lw=0.75),
    )

    ax_a.set_yscale("log")
    ax_a.set_xlim(0, 3050)
    ax_a.set_ylim(0.045, 145.0)
    ax_a.set_xlabel("Effective Rank of ΔW (Participation Ratio, PR)")
    ax_a.set_ylabel("Median Excess Kurtosis κ (log scale)")
    ax_a.set_title("A. Spectral Rank vs. Kurtosis by Layer Depth (OLMo-3 & OLMo-2)", loc="left", pad=7)

    # Custom legend for layer colors + model shapes
    handles_a = [
        mlines.Line2D([], [], color=layer_colors[l], marker="o", ls="none", ms=6,
                      markeredgecolor=C_DARK, markeredgewidth=0.5, label=layer_labels[l])
        for l in ["4", "12", "20", "28"]
    ] + [
        mlines.Line2D([], [], color=C_GRAY, marker="o", ls="none", ms=6,
                      markeredgecolor=C_DARK, markeredgewidth=0.5, label="OLMo-3-7B (RLVR / RL-Zero)"),
        mlines.Line2D([], [], color=C_GRAY, marker="^", ls="none", ms=6.5,
                      markeredgecolor=C_DARK, markeredgewidth=0.5, label="OLMo-2-7B (C3: DPO / RLVR)"),
    ]
    ax_a.legend(handles=handles_a, loc="lower right", fontsize=7.0, ncol=2)

    # --- Panel B: C2 Part B — Matched-Count Zone Transplants (On-Policy CoT KL Closure) ---
    zt = c2["part_b_zone_transplants"]["conditions"]
    z_specs = [
        ("zone1_top7.8", "Zone 1 (Top 7.8% Tail)", C_VERMILION),
        ("zone2_sub7.8", "Zone 2 Sub (7.8% Matched)", C_SKY),
        ("random_7.8", "Random (7.8% Matched)", C_GRAY),
        ("zone2_all92.2", "Zone 2 All (Bot 92.2%)", C_BLUE),
        ("random_92.2", "Random (92.2% Matched)", "#475569"),
        ("full_mlp", "Full MLP (100%)", C_TEAL),
    ]
    z_cl = [float(zt[k]["kl_closure"]) * 100.0 for k, _, _ in z_specs]
    z_cols = [c for _, _, c in z_specs]
    yb = np.arange(len(z_specs))

    ax_b.barh(yb, z_cl, height=0.62, color=z_cols, edgecolor=C_DARK, lw=0.75, alpha=0.88, zorder=3)
    ax_b.axhline(2.5, color="#CBD5E1", linestyle="-", lw=1.0)

    ratio_z1_z2sub = z_cl[0] / z_cl[1]
    for i, val in enumerate(z_cl):
        extra = f"  ({ratio_z1_z2sub:.1f}× vs Zone 2 sub)" if i == 0 else ""
        weight = "bold" if i in (0, 3, 5) else "normal"
        ax_b.text(val + 1.2, i, f"+{val:.1f}%{extra}", va="center", ha="left",
                  fontsize=7.8, fontweight=weight, color=C_DARK)

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([lbl for _, lbl, _ in z_specs], fontsize=8.0)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 102.0)
    ax_b.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_b.set_xlabel("On-Policy CoT KL Closure Toward RL-Zero-Math (%)")
    ax_b.set_title("B. C2 Part B: Matched-Count Zone Causal Leverage (Clean CoT)", loc="left", pad=7)
    ax_b.text(99.0, 1.0, "Matched 7.8%\nCount Controls", ha="right", va="center",
              fontsize=7.4, style="italic", color=C_GRAY)
    ax_b.text(99.0, 4.0, "Full-Budget\nTransplants", ha="right", va="center",
              fontsize=7.4, style="italic", color=C_GRAY)

    # --- Panel C: C2 Part B — Output-Norm-Matched SwiGLU 3-Way Transplants ---
    sw = c2["part_b_swiglu_transplants"]["conditions"]
    sw_specs = [
        ("gate_only", "Gate Only (Raw)", C_AMBER),
        ("gate_norm_matched", "Gate (Norm-Matched)", "#D97706"),
        ("up_only", "Up Only (Raw)", C_SKY),
        ("up_norm_matched", "Up (Norm-Matched)", C_BLUE),
        ("down_only", "Down Only (ΔW_down)", C_VERMILION),
        ("gate_and_down", "Gate + Down", C_GREEN),
        ("full_mlp", "Full MLP", C_TEAL),
    ]
    sw_cl = [float(sw[k]["kl_closure"]) * 100.0 for k, _, _ in sw_specs]
    sw_cols = [c for _, _, c in sw_specs]
    yc = np.arange(len(sw_specs))

    ax_c.barh(yc, sw_cl, height=0.64, color=sw_cols, edgecolor=C_DARK, lw=0.75, alpha=0.88, zorder=3)
    ax_c.axhline(4.5, color="#CBD5E1", linestyle="-", lw=1.0)

    for i, val in enumerate(sw_cl):
        weight = "bold" if sw_specs[i][0] in ("down_only", "up_norm_matched", "gate_norm_matched", "full_mlp") else "normal"
        ax_c.text(val + 1.2, i, f"+{val:.1f}%", va="center", ha="left",
                  fontsize=7.8, fontweight=weight, color=C_DARK)

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([lbl for _, lbl, _ in sw_specs], fontsize=8.0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 95.0)
    ax_c.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_c.set_xlabel("On-Policy CoT KL Closure Toward RL-Zero-Math (%)")
    ax_c.set_title("C. C2 Part B: Output-Norm-Matched SwiGLU 3-Way Hierarchy", loc="left", pad=7)
    ax_c.text(
        92.0, 2.0,
        f"Norm-matched order:\nDown (+{sw_cl[4]:.1f}%) >\nUp (+{sw_cl[3]:.1f}%) >\nGate (+{sw_cl[1]:.1f}%)",
        ha="right", va="center", fontsize=7.4, fontweight="bold", color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc=C_LIGHT_BG, ec="#94A3B8", lw=0.75),
    )

    # --- Panel D: C4 Empirical Fisher Coupling Spearman(F_jj, ||dw||^2) ---
    layers_c4 = ["4", "12", "20", "28"]
    sft_rhos = [float(c4["per_layer"][l]["transitions"]["base_to_think_sft"]["spearman_F_total_vs_dw2_total"]["rho"])
                for l in layers_c4]
    rlz_rhos = [float(c4["per_layer"][l]["transitions"]["base_to_rl_zero_math"]["spearman_F_total_vs_dw2_total"]["rho"])
                for l in layers_c4]
    sft_mean = float(c4["layer_macro_means"]["transitions"]["base_to_think_sft"]["mean_spearman_F_total_vs_dw2_total"])
    rlz_mean = float(c4["layer_macro_means"]["transitions"]["base_to_rl_zero_math"]["mean_spearman_F_total_vs_dw2_total"])

    x_d = np.arange(len(layers_c4) + 1)
    sft_plot = sft_rhos + [sft_mean]
    rlz_plot = rlz_rhos + [rlz_mean]
    bw_d = 0.35

    ax_d.axhline(0.0, color=C_DARK, lw=1.0, zorder=2)
    ax_d.axvline(3.5, color="#94A3B8", linestyle="--", lw=1.0, zorder=1)
    ax_d.bar(x_d - bw_d / 2, sft_plot, width=bw_d, color=C_AMBER, edgecolor=C_DARK, lw=0.75, alpha=0.90,
             label=f"Base→Think-SFT (Mean ρ = {sft_mean:+.3f})", zorder=3)
    ax_d.bar(x_d + bw_d / 2, rlz_plot, width=bw_d, color=C_PURPLE, edgecolor=C_DARK, lw=0.75, alpha=0.90,
             label=f"Base→RL-Zero-Math (Mean ρ = {rlz_mean:+.3f}, uniform)", zorder=3)

    for i, (vs, vr) in enumerate(zip(sft_plot, rlz_plot)):
        va_s = "bottom" if vs >= 0 else "top"
        off_s = 0.010 if vs >= 0 else -0.012
        ax_d.text(x_d[i] - bw_d / 2, vs + off_s, f"{vs:+.3f}", ha="center", va=va_s,
                  fontsize=7.3, fontweight="bold", color="#B45309")
        va_r = "bottom" if vr >= 0 else "top"
        off_r = 0.010 if vr >= 0 else -0.012
        ax_d.text(x_d[i] + bw_d / 2, vr + off_r, f"{vr:+.3f}", ha="center", va=va_r,
                  fontsize=7.3, fontweight="bold", color=C_PURPLE)

    ax_d.set_ylim(-0.44, 0.14)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(["L4", "L12", "L20", "L28", "Macro\nMean"], fontsize=8.2)
    ax_d.set_ylabel("Spearman ρ(F_jj, ||Δw_j||²)")
    ax_d.set_title("D. C4 Empirical Fisher Coupling: SFT Anti-Aligned vs. RL-Zero Uniform", loc="left", pad=7)
    ax_d.legend(loc="lower right", fontsize=7.5)

    fig.suptitle(
        "Law 3B: Spectral Rank Compression, Delocalization, and Causal Leverage",
        fontsize=12.4, fontweight="bold", y=0.985, color=C_DARK,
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
    print("Generated 4 V5.1 publication figures (300-DPI PNG + PDF):")
    for png, pdf in outputs:
        print(f"  - {png} ({png.stat().st_size:,} bytes)")
        print(f"  - {pdf} ({pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
