"""Generate publication-grade V4 figures dynamically from persisted V4 JSON results.

Reads all numbers dynamically from `studies/clean_neuron_evolution/results/v4/*.json`
(zero hardcoded numbers) and writes 3 figures (PNG at 220 DPI + vector PDF) to
`studies/clean_neuron_evolution/figures/`:
  1. v4_fig1_quantile_bpr_and_92pct_bridge.{png,pdf}
  2. v4_fig2_alignment_free_halign_and_k1.{png,pdf}
  3. v4_fig3_forensic_neuron_gallery.{png,pdf}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RES_V4 = ROOT / "results" / "v4"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito inspired palette
C_BLUE = "#0072B2"
C_VERMILION = "#D55E00"
C_GREEN = "#009E73"
C_AMBER = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#64748B"
C_DARK = "#1E293B"
C_LIGHT_BG = "#F8FAFC"


def load_v4(filename: str) -> dict[str, Any]:
    path = RES_V4 / filename
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CBD5E1",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# ---------------------------------------------------------------------------
# Figure 1: Quantile 3-Factor BPR_kl & Measurement C 92.2% Bridge
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    olmo = load_v4("v4_quantile_bpr_olmo3-7b.json")
    pyth = load_v4("v4_quantile_bpr_pythia6.9b.json")

    bin_order = ["top_1pct", "top_7.8pct", "upper_bulk", "lower_bulk", "bot_92.2pct"]
    bin_labels = [
        "Top 1%\n(99–100%)",
        "Top 7.8%\n(92.2–100%)",
        "Upper Bulk\n(50–92.2%)",
        "Lower Bulk\n(0–50%)",
        "Bottom 92.2%\n(0–92.2%)",
    ]

    fig = plt.figure(figsize=(14.2, 6.2), dpi=220)
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.22, 1.0],
        height_ratios=[1.0, 1.0],
        wspace=0.26,
        hspace=0.30,
    )

    ax_olmo = fig.add_subplot(gs[0, 0])
    ax_pyth = fig.add_subplot(gs[1, 0], sharex=ax_olmo)
    ax_c = fig.add_subplot(gs[:, 1])

    x = np.arange(len(bin_order))
    w = 0.25

    def plot_quantile_panel(ax: plt.Axes, data: dict[str, Any], title: str, show_xlabel: bool) -> None:
        ov = data["measurement_a_quantile_bpr"]["overall"]
        bpr = np.array([ov[b]["BPR_kl_raw_imm"] for b in bin_order], dtype=float)
        bpr_lo = np.array([ov[b]["BPR_kl_raw_imm_ci95"][0] for b in bin_order], dtype=float)
        bpr_hi = np.array([ov[b]["BPR_kl_raw_imm_ci95"][1] for b in bin_order], dtype=float)
        bpr_err = np.vstack([np.maximum(0.0, bpr - bpr_lo), np.maximum(0.0, bpr_hi - bpr)])

        f1 = np.array([ov[b]["F1"] for b in bin_order], dtype=float)
        f3 = np.array([ov[b]["F3_imm"] for b in bin_order], dtype=float)

        # Shade bottom-92.2% isotropic regime
        ax.axvspan(1.5, len(bin_order) - 0.5, color="#F1F5F9", alpha=0.85, zorder=0)
        ax.axvline(1.5, color=C_VERMILION, lw=1.25, ls=":", zorder=2)

        ax.axhline(1.0, color=C_DARK, lw=1.1, ls="--", zorder=2, label="Isotropic superposition (1.0)")

        ax.bar(
            x - w, bpr, width=w, color=C_BLUE, edgecolor="white", linewidth=0.6,
            yerr=bpr_err, capsize=2.8, error_kw={"elinewidth": 1.0, "ecolor": "#0F172A"},
            label=r"$\mathrm{BPR}_{\mathrm{kl,raw}}$ (95% CI)", zorder=3,
        )
        ax.bar(
            x, f1, width=w, color=C_AMBER, edgecolor="white", linewidth=0.6,
            label=r"$F_1$ (Activation energy)", zorder=3,
        )
        ax.bar(
            x + w, f3, width=w, color=C_GREEN, edgecolor="white", linewidth=0.6,
            label=r"$F_3$ (Matched-norm align)", zorder=3,
        )

        # Annotate top-1% BPR and bottom-92.2% BPR dynamically
        ax.text(
            x[0] - w, bpr_hi[0] * 1.12, f"{bpr[0]:.2f}×",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE,
        )
        ax.text(
            x[4] - w, bpr_hi[4] * 1.12, f"{bpr[4]:.2f}×",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE,
        )

        ax.set_yscale("log")
        ax.set_ylim(0.14, 14.0)
        ax.set_yticks([0.2, 0.5, 1.0, 2.0, 5.0, 10.0])
        ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_ylabel("Native / Rotated Ratio\n(log scale)")
        ax.set_title(title, loc="left", pad=6)

        if show_xlabel:
            ax.set_xticks(x)
            ax.set_xticklabels(bin_labels, fontsize=8.5)
            # Annotate Goodfire Nov 10 92.2% boundary in open upper-right region of A2
            ax.text(
                1.58, 9.8, "Goodfire Nov 10: 92.2% boundary  →",
                ha="left", va="top", fontsize=8.3, fontweight="bold", color=C_VERMILION,
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_VERMILION, alpha=0.95, lw=0.85),
            )
        else:
            plt.setp(ax.get_xticklabels(), visible=False)
            ax.legend(loc="upper right", ncol=2, fontsize=7.6, handlelength=1.4, columnspacing=0.9)

    plot_quantile_panel(
        ax_olmo, olmo,
        "A1. OLMo-3-7B (SwiGLU): Tail-Only BPR Driven by $F_1$, Flat 1.0× in Bottom 92.2%",
        show_xlabel=False,
    )
    plot_quantile_panel(
        ax_pyth, pyth,
        "A2. Pythia-6.9B (Biased GELU): Flat ~1.0× BPR Across All Activation Quantiles",
        show_xlabel=True,
    )

    # Right panel: Measurement C Layer-Wide Weak-Activation Ablation Curve
    mc_o = olmo["measurement_c_layer_wide_ablation"]
    mc_p = pyth["measurement_c_layer_wide_ablation"]
    q_levels = mc_o["q_levels"]
    q_keys = [f"q_{q}" for q in q_levels]
    q_labels = [f"{q*100:.1f}%" if abs(q * 100 - round(q * 100)) > 1e-6 else f"{int(round(q*100))}%" for q in q_levels]
    xq = np.arange(len(q_levels))

    o_by_q = mc_o["targets"]["all_4_layers"]["by_q"]
    p_by_q = mc_p["targets"]["all_4_layers"]["by_q"]

    o_nat = [o_by_q[k]["pct_loss_increase_native"] for k in q_keys]
    o_rot = [o_by_q[k]["pct_loss_increase_rot"] for k in q_keys]
    p_nat = [p_by_q[k]["pct_loss_increase_native"] for k in q_keys]
    p_rot = [p_by_q[k]["pct_loss_increase_rot"] for k in q_keys]

    o_kl_922 = o_by_q["q_0.922"]["kl_ratio_rot_over_native"]
    p_kl_922 = p_by_q["q_0.922"]["kl_ratio_rot_over_native"]

    idx_922 = q_keys.index("q_0.922")
    ax_c.axvline(idx_922, color=C_GRAY, lw=1.2, ls=":", zorder=1)

    ax_c.plot(xq, o_nat, "-o", color=C_BLUE, lw=2.2, ms=6.0, label="OLMo-3-7B (SwiGLU) — Native")
    ax_c.plot(xq, o_rot, "--s", color=C_BLUE, lw=2.0, ms=5.5, alpha=0.85, label="OLMo-3-7B (SwiGLU) — Haar-Rotated")
    ax_c.plot(xq, p_nat, "-o", color=C_VERMILION, lw=2.2, ms=6.0, label="Pythia-6.9B (GELU) — Native")
    ax_c.plot(xq, p_rot, "--s", color=C_VERMILION, lw=2.0, ms=5.5, alpha=0.85, label="Pythia-6.9B (GELU) — Haar-Rotated")

    # Fill between native and rotated at all q to highlight direction of gap
    ax_c.fill_between(xq, o_nat, o_rot, color=C_BLUE, alpha=0.10)
    ax_c.fill_between(xq, p_nat, p_rot, color=C_VERMILION, alpha=0.08)

    # Annotate q=92.2% rot/nat KL ratios dynamically
    ax_c.annotate(
        f"OLMo-3-7B @ 92.2%\nrot/nat KL = {o_kl_922:.2f}×\n(SwiGLU protects bulk)",
        xy=(idx_922, o_rot[idx_922]),
        xytext=(idx_922 - 1.82, o_rot[idx_922] + 1.85),
        fontsize=8.2, fontweight="bold", color=C_BLUE,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_BLUE, lw=0.9, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1, connectionstyle="arc3,rad=-0.15"),
    )
    ax_c.annotate(
        f"Pythia-6.9B @ 92.2%\nrot/nat KL = {p_kl_922:.2f}×\n(Biased GELU inverts)",
        xy=(idx_922, p_nat[idx_922]),
        xytext=(idx_922 - 1.85, p_nat[idx_922] + 1.45),
        fontsize=8.2, fontweight="bold", color=C_VERMILION,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=C_VERMILION, lw=0.9, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=1.1, connectionstyle="arc3,rad=0.15"),
    )

    ax_c.text(
        idx_922 + 0.06, 0.35, "q = 92.2%\n(Goodfire)",
        fontsize=7.8, color="#475569", ha="left", va="bottom",
    )

    ax_c.set_xticks(xq)
    ax_c.set_xticklabels(q_labels, fontsize=8.8)
    ax_c.set_xlabel("Fraction of Weakest Activations Zeroed Across 4 Layers (q)")
    ax_c.set_ylabel(r"Relative NLL Increase ($\Delta\%$ NLL)")
    ax_c.set_ylim(0.0, max(max(o_rot), max(p_rot), max(p_nat)) * 1.14)
    ax_c.set_title("B. Layer-Wide Weak Ablation (Native vs. Haar-Rotated)", loc="left", pad=6)
    ax_c.legend(loc="upper left", fontsize=8.0)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.93, bottom=0.11)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"v4_fig1_quantile_bpr_and_92pct_bridge.{ext}"
        fig.savefig(out, dpi=220 if ext == "png" else None)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Alignment-Free H_ALIGN & K*=1 Inversion + Restricted K*>=2 d_old
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    s_p160 = load_v4("v4_pythia160m_summary.json")
    s_p69 = load_v4("v4_pythia6.9b_summary.json")
    s_o3 = load_v4("v4_olmo3-7b_summary.json")

    models = [
        ("Pythia-160M", s_p160, C_BLUE, "o"),
        ("Pythia-6.9B", s_p69, C_VERMILION, "s"),
        ("OLMo-3-7B", s_o3, C_GREEN, "^"),
    ]

    fig = plt.figure(figsize=(14.0, 5.9), dpi=220)
    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[1.22, 1.0],
        height_ratios=[1.08, 0.92],
        wspace=0.25,
        hspace=0.38,
    )

    ax_h = fig.add_subplot(gs[:, 0])
    ax_cos = fig.add_subplot(gs[0, 1])
    ax_dold = fig.add_subplot(gs[1, 1])

    # Left panel: Alignment-Free H_ALIGN (zero Procrustes)
    # Smooth monotone x-transform so 0%, 0.5-0.7%, 2%, 5%, 100% are cleanly separated
    def x_map(pct: float) -> float:
        return float(np.log10(1.0 + pct * 8.0))

    x_etok = -0.45
    ax_h.axvline(-0.20, color="#94A3B8", lw=1.0, ls=":", zorder=1)
    ax_h.axhline(0.50, color=C_DARK, lw=1.0, ls="--", zorder=1)
    ax_h.text(x_map(100.0), 0.508, "Chance (0.50)", ha="right", va="bottom", fontsize=7.8, color="#475569")

    # Small horizontal offsets for E_tok markers so they don't overlap
    etok_offsets = [-0.06, 0.0, 0.06]
    for (name, s, color, marker), dx in zip(models, etok_offsets):
        p2 = s["cohorts"]["real_all"]["p2_h_align"]
        ckpts = s["checkpoints"]
        pcts = s["ckpt_pcts"]
        xs = np.array([x_map(p) for p in pcts], dtype=float)

        probe_m = np.array([p2["by_ckpt"][c]["auroc_probe_ci"]["mean"] for c in ckpts])
        probe_lo = np.array([p2["by_ckpt"][c]["auroc_probe_ci"]["ci_low"] for c in ckpts])
        probe_hi = np.array([p2["by_ckpt"][c]["auroc_probe_ci"]["ci_high"] for c in ckpts])

        neur_m = np.array([p2["by_ckpt"][c]["auroc_neuron_ci"]["mean"] for c in ckpts])
        neur_lo = np.array([p2["by_ckpt"][c]["auroc_neuron_ci"]["ci_low"] for c in ckpts])
        neur_hi = np.array([p2["by_ckpt"][c]["auroc_neuron_ci"]["ci_high"] for c in ckpts])

        etok = p2["auroc_emb_to_final_ci"]
        ax_h.errorbar(
            [x_etok + dx], [etok["mean"]],
            yerr=[[etok["mean"] - etok["ci_low"]], [etok["ci_high"] - etok["mean"]]],
            fmt="D", color=color, ms=6.2, capsize=2.8, elinewidth=1.1, zorder=5,
        )

        ax_h.plot(xs, probe_m, linestyle="-", marker=marker, color=color, lw=2.2, ms=6.0, label=f"{name}: Probe $H(t)\\to T_{{\\mathrm{{final}}}}$")
        ax_h.fill_between(xs, probe_lo, probe_hi, color=color, alpha=0.12)

        ax_h.plot(xs, neur_m, linestyle="--", marker=marker, color=color, lw=1.8, ms=5.2, mfc="white", label=f"{name}: Neuron $a_j(t)\\to T_{{\\mathrm{{final}}}}$")
        ax_h.fill_between(xs, neur_lo, neur_hi, color=color, alpha=0.07)

    # Annotate the early probe-vs-neuron gap at 0.5-0.7%
    p160_early_gap = s_p160["cohorts"]["real_all"]["p2_h_align"]["by_ckpt"]["step1000"]["probe_minus_neuron_ci"]["mean"]
    o3_early_gap = s_o3["cohorts"]["real_all"]["p2_h_align"]["by_ckpt"]["stage1-step7000"]["probe_minus_neuron_ci"]["mean"]
    ax_h.annotate(
        f"Zero-Procrustes $H_{{\\mathrm{{ALIGN}}}}$ gap\nat 0.5–0.7% pretraining:\n"
        f"+{p160_early_gap:.2f} (Pythia-160M), +{o3_early_gap:.2f} (OLMo-3-7B)",
        xy=(x_map(0.65), 0.84),
        xytext=(x_map(5.2), 0.72),
        fontsize=8.0, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#94A3B8", lw=0.9, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )

    tick_xs = [x_etok, x_map(0.0), x_map(0.6), x_map(2.0), x_map(5.0), x_map(100.0)]
    tick_lbls = [r"$E_{\mathrm{tok}}$", "0%", "0.5–0.7%", "2%", "5%", "100%"]
    ax_h.set_xticks(tick_xs)
    ax_h.set_xticklabels(tick_lbls, fontsize=8.8)
    ax_h.set_xlim(-0.68, x_map(100.0) + 0.16)
    ax_h.set_ylim(0.42, 1.04)
    ax_h.set_xlabel("Pretraining Progress (Static Token Embedding $E_{\\mathrm{tok}}$ & Checkpoints)")
    ax_h.set_ylabel("Held-Out AUROC Predicting Final Top-Token Set $T_{\\mathrm{final}}$")
    ax_h.set_title("A. Alignment-Free $H_{\\mathrm{ALIGN}}$ (Zero Procrustes): Subspace Leads Neuron", loc="left", pad=6)
    ax_h.legend(loc="lower right", fontsize=7.6, ncol=1)

    # Top-right panel: h_perp within-cluster cosine tightness (rare_tail vs rotated)
    xm = np.arange(len(models))
    w = 0.32
    m_labels = [m[0] for m in models]

    rare_cos = np.array([m[1]["cohorts"]["rare_tail"]["h_perp_within_cluster_cos_ci"]["mean"] for m in models])
    rare_lo = np.array([m[1]["cohorts"]["rare_tail"]["h_perp_within_cluster_cos_ci"]["ci_low"] for m in models])
    rare_hi = np.array([m[1]["cohorts"]["rare_tail"]["h_perp_within_cluster_cos_ci"]["ci_high"] for m in models])
    rare_err = np.vstack([rare_cos - rare_lo, rare_hi - rare_cos])

    rot_cos = np.array([m[1]["cohorts"]["rotated"]["h_perp_within_cluster_cos_ci"]["mean"] for m in models])
    rot_lo = np.array([m[1]["cohorts"]["rotated"]["h_perp_within_cluster_cos_ci"]["ci_low"] for m in models])
    rot_hi = np.array([m[1]["cohorts"]["rotated"]["h_perp_within_cluster_cos_ci"]["ci_high"] for m in models])
    rot_err = np.vstack([rot_cos - rot_lo, rot_hi - rot_cos])

    ax_cos.bar(
        xm - w / 2, rare_cos, width=w, color=C_BLUE, edgecolor="white",
        yerr=rare_err, capsize=3.0, error_kw={"elinewidth": 1.1, "ecolor": "#0F172A"},
        label="Rare-Tail (Native)", zorder=3,
    )
    ax_cos.bar(
        xm + w / 2, rot_cos, width=w, color=C_GRAY, edgecolor="white", alpha=0.85,
        yerr=rot_err, capsize=3.0, error_kw={"elinewidth": 1.1, "ecolor": "#0F172A"},
        label="Haar-Rotated (Diffuse $K^*=1$)", zorder=3,
    )

    for i in range(len(models)):
        ax_cos.text(xm[i] - w / 2, rare_hi[i] + 0.025, f"{rare_cos[i]:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_BLUE)
        ax_cos.text(xm[i] + w / 2, rot_hi[i] + 0.025, f"{rot_cos[i]:.2f}", ha="center", va="bottom", fontsize=8.0, color="#475569")

    ax_cos.set_xticks(xm)
    ax_cos.set_xticklabels(m_labels, fontsize=8.8)
    ax_cos.set_ylim(0.0, 1.03)
    ax_cos.set_ylabel(r"Within-Cluster $\cos(h_\perp)$")
    ax_cos.set_title("B1. $K^*=1$ Inversion: Rotated Directions Are Diffuse Clouds", loc="left", pad=6)
    ax_cos.legend(loc="upper right", fontsize=7.8)

    # Bottom-right panel: Restricted K*>=2 d_old (95% CIs all crossing 0)
    dold_specs = [
        ("Pythia-160M\n(All Real)", s_p160["cohorts"]["real_all"]["restricted_k_ge_2"]["d_old_ci"], C_BLUE),
        ("Pythia-160M\n(LangGao RG)", s_p160["cohorts"]["langgao_rg"]["restricted_k_ge_2"]["d_old_ci"], C_SKY),
        ("Pythia-6.9B\n(All Real)", s_p69["cohorts"]["real_all"]["restricted_k_ge_2"]["d_old_ci"], C_VERMILION),
        ("OLMo-3-7B\n(All Real)", s_o3["cohorts"]["real_all"]["restricted_k_ge_2"]["d_old_ci"], C_GREEN),
    ]
    xd = np.arange(len(dold_specs))
    ax_dold.axhline(0.0, color=C_DARK, lw=1.15, ls="--", zorder=2)

    for i, (lbl, ci, col) in enumerate(dold_specs):
        m = ci["mean"]
        lo = ci["ci_low"]
        hi = ci["ci_high"]
        n = ci["n"]
        ax_dold.errorbar(
            [xd[i]], [m],
            yerr=[[m - lo], [hi - m]],
            fmt="o", color=col, ms=7.2, capsize=4.5, elinewidth=2.0, zorder=4,
        )
        ax_dold.text(
            xd[i], hi + 0.022, f"{m:+.3f}\n(n={n})",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col,
        )

    ax_dold.set_xticks(xd)
    ax_dold.set_xticklabels([d[0] for d in dold_specs], fontsize=8.3)
    ax_dold.set_xlim(-0.55, len(dold_specs) - 0.45)
    ax_dold.set_ylim(-0.34, 0.39)
    ax_dold.set_ylabel(r"Restricted $K^*\!\geq\!2$  $d_{\mathrm{old}}$")
    ax_dold.set_title(r"B2. Restricted $K^*\!\geq\!2$ Primacy ($d_{\mathrm{old}}$): All 95% CIs Cross 0", loc="left", pad=6)

    fig.subplots_adjust(left=0.065, right=0.985, top=0.92, bottom=0.11)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"v4_fig2_alignment_free_halign_and_k1.{ext}"
        fig.savefig(out, dpi=220 if ext == "png" else None)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Forensic Neuron Gallery Table / Card Visual
# ---------------------------------------------------------------------------
def format_tokens(snippets: list[dict[str, Any]], k: int = 5, max_line_chars: int = 34) -> str:
    toks = []
    for s in snippets[:k]:
        t = s["peak_token"].replace("\n", "\\n").replace("\t", "\\t")
        toks.append(f"'{t.strip()}'" if t.strip() else repr(t))
    joined = ", ".join(toks)
    if len(joined) <= max_line_chars:
        return joined
    # Wrap cleanly onto 2 lines without splitting a token
    line1, line2 = [], []
    cur = 0
    for tok in toks:
        add = len(tok) + (2 if line1 else 0)
        if not line1 or (cur + add <= max_line_chars and not line2):
            line1.append(tok)
            cur += add
        else:
            line2.append(tok)
    if line2:
        return ", ".join(line1) + ",\n" + ", ".join(line2)
    return joined


def make_fig3() -> None:
    g_p160 = load_v4("v4_pythia160m_gallery.json")
    g_o3 = load_v4("v4_olmo3-7b_gallery.json")

    p160_map = {n["uid"].split(":", 1)[-1]: n for n in g_p160["neurons"]}
    o3_map = {n["uid"].split(":", 1)[-1]: n for n in g_o3["neurons"]}

    rows_spec = [
        ("Pythia-160M", "LangGao RG", "L03N2342+", g_p160, p160_map["L03N2342+"], "#EFF6FF", C_BLUE),
        ("Pythia-160M", "LangGao RG", "L06N203+",  g_p160, p160_map["L06N203+"],  "#F8FAFC", C_BLUE),
        ("Pythia-160M", "LangGao RG", "L08N387+",  g_p160, p160_map["L08N387+"],  "#EFF6FF", C_BLUE),
        ("Pythia-160M", "LangGao RG", "L06N643+",  g_p160, p160_map["L06N643+"],  "#F8FAFC", C_BLUE),
        ("OLMo-3-7B",   "Rare Tail",  "L04N1659-", g_o3,   o3_map["L04N1659-"],   "#ECFDF5", C_GREEN),
        ("OLMo-3-7B",   "Rare Tail",  "L04N3363-", g_o3,   o3_map["L04N3363-"],   "#F8FAFC", C_GREEN),
    ]

    fig, ax = plt.subplots(figsize=(15.0, 5.8), dpi=220)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Title & subtitle
    ax.text(
        0.005, 0.965,
        "Forensic Neuron Evolution Gallery: Raw Top-5 Activating Tokens Across Pretraining",
        fontsize=12.5, fontweight="bold", color=C_DARK, ha="left", va="top",
    )
    ax.text(
        0.005, 0.915,
        "Zero-procrustes audit of 4 Lang Gao Pythia-160M pure RG neurons and 2 OLMo-3-7B rare-tail neurons — early (0.5–0.7%) top tokens show near-zero overlap with final (100%) concepts.",
        fontsize=8.9, color="#475569", ha="left", va="top",
    )

    # Column layout (normalized x coordinates)
    cols = [
        ("Neuron\n(Model / Cohort)", 0.005, 0.145),
        ("Early (0.5%–0.7%)\nRaw Top-5 Tokens", 0.155, 0.375),
        ("Mid (5%)\nRaw Top-5 Tokens", 0.385, 0.605),
        ("Final (100%)\nRaw Top-5 Tokens", 0.615, 0.805),
        ("Jaccard\n(Early / 5%)", 0.815, 0.895),
        ("K*", 0.900, 0.935),
        ("d_old", 0.940, 0.995),
    ]

    # Header bar
    header_y = 0.81
    header_h = 0.075
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.003, header_y), 0.994, header_h,
        boxstyle="round,pad=0.004,rounding_size=0.008",
        facecolor=C_DARK, edgecolor="none",
    ))
    for title, x0, x1 in cols:
        ha = "center" if x0 > 0.80 else "left"
        tx = (x0 + x1) / 2.0 if ha == "center" else x0 + 0.006
        ax.text(
            tx, header_y + header_h / 2.0, title,
            fontsize=8.6, fontweight="bold", color="white",
            ha=ha, va="center", linespacing=1.18,
        )

    # Rows
    n_rows = len(rows_spec)
    top_y = 0.785
    row_h = 0.108
    gap = 0.015

    for idx, (model_name, cohort_name, nid, gdoc, nrec, bg_col, accent) in enumerate(rows_spec):
        # Extra visual divider between Pythia-160M and OLMo-3-7B
        extra_gap = 0.022 if idx >= 4 else 0.0
        y0 = top_y - (idx + 1) * row_h - idx * gap - extra_gap

        if idx == 4:
            div_y = y0 + row_h + 0.014
            ax.plot([0.005, 0.995], [div_y, div_y], color="#94A3B8", lw=1.0, ls="--")

        ax.add_patch(mpatches.FancyBboxPatch(
            (0.003, y0), 0.994, row_h,
            boxstyle="round,pad=0.003,rounding_size=0.008",
            facecolor=bg_col, edgecolor="#CBD5E1", linewidth=0.7,
        ))
        # Left color accent stripe
        ax.add_patch(mpatches.Rectangle(
            (0.003, y0), 0.0055, row_h, facecolor=accent, edgecolor="none",
        ))

        ek0, ek1 = gdoc["early_harvest_revisions"][0], gdoc["early_harvest_revisions"][1]
        tok_e0 = format_tokens(nrec["snippets_t_early"][ek0], k=5)
        tok_e1 = format_tokens(nrec["snippets_t_early"][ek1], k=5)
        tok_fin = format_tokens(nrec["snippets_t_final"], k=5)

        j_e0 = nrec["two_sided_early_to_final"][ek0]["jaccard"]
        j_e1 = nrec["two_sided_early_to_final"][ek1]["jaccard"]
        k_star = nrec["k_star"]
        d_old = nrec["causal_upstream"]["d_old"]
        d_old_str = f"{d_old:+.3f}" if d_old is not None else "N/A\n(tied τ)"

        yc = y0 + row_h / 2.0

        # Col 0: Neuron + Model/Cohort
        ax.text(
            cols[0][1] + 0.010, yc + 0.017, nid,
            fontsize=9.3, fontweight="bold", color=accent, ha="left", va="center",
        )
        ax.text(
            cols[0][1] + 0.010, yc - 0.019, f"{model_name} · {cohort_name}",
            fontsize=7.6, color="#475569", ha="left", va="center",
        )

        # Col 1-3: Top-5 tokens (monospace, parse_math=False so '$' tokens render literally)
        ax.text(
            cols[1][1] + 0.006, yc, tok_e0,
            fontsize=8.0, family="DejaVu Sans Mono", color="#334155",
            ha="left", va="center", parse_math=False, linespacing=1.25,
        )
        ax.text(
            cols[2][1] + 0.006, yc, tok_e1,
            fontsize=8.0, family="DejaVu Sans Mono", color="#334155",
            ha="left", va="center", parse_math=False, linespacing=1.25,
        )
        ax.text(
            cols[3][1] + 0.006, yc, tok_fin,
            fontsize=8.0, family="DejaVu Sans Mono", fontweight="bold", color="#0F172A",
            ha="left", va="center", parse_math=False, linespacing=1.25,
        )

        # Col 4: Jaccard (Early / 5%)
        ax.text(
            (cols[4][1] + cols[4][2]) / 2.0, yc, f"{j_e0:.3f} / {j_e1:.3f}",
            fontsize=8.3, color=C_DARK, ha="center", va="center",
        )

        # Col 5: K*
        ax.text(
            (cols[5][1] + cols[5][2]) / 2.0, yc, f"{k_star}",
            fontsize=9.0, fontweight="bold", color=C_DARK, ha="center", va="center",
        )

        # Col 6: d_old
        d_col = C_VERMILION if (d_old is not None and d_old < 0) else "#475569"
        ax.text(
            (cols[6][1] + cols[6][2]) / 2.0, yc, d_old_str,
            fontsize=8.2, fontweight="bold" if d_old is not None else "normal",
            color=d_col, ha="center", va="center", linespacing=1.05,
        )

    ax.text(
        0.005, 0.012,
        "Note: Top-5 peak tokens harvested directly from top-activating held-out contexts at each checkpoint. Jaccard compares top-32 activating token sets against 100%. "
        "OLMo-3-7B d_old is N/A when both clusters share identical birth checkpoint (tied τ).",
        fontsize=7.6, color="#64748B", ha="left", va="bottom",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"v4_fig3_forensic_neuron_gallery.{ext}"
        fig.savefig(out, dpi=220 if ext == "png" else None)
    plt.close(fig)


def main() -> None:
    set_pub_style()
    make_fig1()
    make_fig2()
    make_fig3()
    expected = [
        "v4_fig1_quantile_bpr_and_92pct_bridge.png",
        "v4_fig1_quantile_bpr_and_92pct_bridge.pdf",
        "v4_fig2_alignment_free_halign_and_k1.png",
        "v4_fig2_alignment_free_halign_and_k1.pdf",
        "v4_fig3_forensic_neuron_gallery.png",
        "v4_fig3_forensic_neuron_gallery.pdf",
    ]
    for name in expected:
        p = FIG_DIR / name
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty output: {p}"
        print(f"OK  {p}  ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
