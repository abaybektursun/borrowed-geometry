#!/usr/bin/env python3
"""Render Publication Figure 7: Phase VI (Exp 17E DeepSeek Engram + Exp 17F Goodfire Math vs Logic)."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_17E = ROOT / "results" / "exp17e_engram" / "summary.json"
RES_17F_Q25 = ROOT / "results" / "exp17f_goodfire" / "qwen25_goodfire.json"
RES_17F_Q30 = ROOT / "results" / "exp17f_goodfire" / "qwen3_30b_goodfire.json"
OUT_PNG = ROOT / "results" / "phase5_figures" / "fig7_phase6_engram_and_goodfire.png"


def main() -> None:
    d17e = json.loads(RES_17E.read_text(encoding="utf-8"))
    q25 = json.loads(RES_17F_Q25.read_text(encoding="utf-8"))
    q30 = json.loads(RES_17F_Q30.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig = plt.figure(figsize=(16.5, 9.8), dpi=220)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.0], width_ratios=[1.25, 1.0], hspace=0.38, wspace=0.25)

    # ------------------------------------------------------------------
    # Panel A (Top-Left, spanning full top? No: Top-Left = Qwen3-30B 4-Shell)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    q30_cfgs = q30["configs"]
    order_a = [
        ("K0_intact", "Intact\nK=0"),
        ("K24_sym", "K=24\nL12-35"),
        ("asym_L8_35", "L8-35\nK=28 +ALU"),
        ("asym_L12_39", "L12-39\nK=28 -ALU"),
        ("K32_sym", "K=32\nL8-39"),
        ("asym_L4_39", "L4-39\nK=36 -L4-7"),
        ("asym_L8_43", "L8-43\nK=36 -L40-43"),
        ("row_shuffle_K24", "RowShuf\nK=24"),
    ]
    x = np.arange(len(order_a))
    w = 0.19
    series_a = [
        ("Assoc Copy (Attn)", [q30_cfgs[k]["per_benchmark"]["logic_assoc_copy"]["exact_match"] * 100 for k, _ in order_a], "#1f77b4"),
        ("Multi-Digit Add (3d+2d)", [0.5 * (q30_cfgs[k]["regime_summary"]["arith_no_carry"] + q30_cfgs[k]["regime_summary"]["arith_with_carry"]) * 100 for k, _ in order_a], "#d62728"),
        ("1d Mul Table (ROM)", [q30_cfgs[k]["regime_summary"]["arith_mul_table"] * 100 for k, _ in order_a], "#ff7f0e"),
        ("Trivia-100 (ROM)", [q30_cfgs[k]["regime_summary"]["closed_book_trivia"] * 100 for k, _ in order_a], "#2ca02c"),
    ]
    for idx, (label, vals, color) in enumerate(series_a):
        offset = (idx - 1.5) * w
        ax_a.bar(x + offset, vals, width=w, label=label, color=color, edgecolor="white", linewidth=0.5, alpha=0.92)

    # Highlight the matched-K=28 ALU double dissociation box
    ax_a.axvspan(1.55, 3.45, color="#fdecea", alpha=0.55, zorder=0)
    ax_a.annotate(
        "Exact 4-Layer ALU (L36..39)\nMatched K=28 (-16.9B):\n96% -> 22.5% (-73.5 pp)!",
        xy=(3 - 0.5 * w, 24),
        xytext=(4.75, 84),
        fontsize=8.0,
        fontweight="bold",
        color="#9b1c1c",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d62728", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.4, connectionstyle="arc3,rad=0.14"),
    )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in order_a], fontsize=7.3)
    ax_a.set_ylabel("Exact Multi-Token Accuracy (%)")
    ax_a.set_ylim(0, 126)
    ax_a.set_title("A. Exp 17F: Qwen3-30B-A3B 4-Shell Anatomy of Arithmetic vs. ROM vs. Attention", fontweight="bold", loc="left", fontsize=10.5)
    ax_a.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.6, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel B (Top-Right): Qwen2.5-7B Tropical Carry Kink + SwiGLU Rescue
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    q25_cfgs = q25["configs"]
    order_b = [
        ("intact", "Intact"),
        ("L10_17_raw", "0%-MLP\nRaw"),
        ("L10_17_rung1_rmsnorm", "Rung 1\nRMSNorm"),
        ("L10_17_rung2_bias", "Rung 2\nBiasOnly"),
        ("L10_17_carry_cartridge_plugged", "+SwiGLU\nCarryCart"),
        ("L10_17_rowshuffle", "RowShuf\n(Attn)"),
    ]
    xb = np.arange(len(order_b))
    wb = 0.19
    series_b = [
        ("Assoc Copy", [q25_cfgs[k]["per_benchmark"]["logic_assoc_copy"]["exact_match"] * 100 for k, _ in order_b], "#1f77b4"),
        ("3d No-Carry", [q25_cfgs[k]["per_benchmark"]["arith_add3_nocarry"]["exact_match"] * 100 for k, _ in order_b], "#17becf"),
        ("3d Multi-Carry", [q25_cfgs[k]["per_benchmark"]["arith_add3_multicarry"]["exact_match"] * 100 for k, _ in order_b], "#d62728"),
        ("Trivia-100", [q25_cfgs[k]["per_benchmark"]["trivia_2shot_100"]["exact_match"] * 100 for k, _ in order_b], "#2ca02c"),
    ]
    for idx, (label, vals, color) in enumerate(series_b):
        offset = (idx - 1.5) * wb
        ax_b.bar(xb + offset, vals, width=wb, label=label, color=color, edgecolor="white", linewidth=0.5, alpha=0.92)

    ax_b.annotate(
        "-18 pp carry kink\n(84% vs 66%)",
        xy=(3 + 0.5 * wb, 66.5),
        xytext=(1.75, 48),
        fontsize=7.7,
        fontweight="bold",
        color="#9b1c1c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#d62728", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
    )
    ax_b.annotate(
        "+34 pp rescue -> 100%\nUnplug diff = 0.0!",
        xy=(4 + 0.5 * wb, 100.5),
        xytext=(3.15, 114),
        fontsize=7.7,
        fontweight="bold",
        color="#0f5132",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#e9f7ef", edgecolor="#2ca02c", alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in order_b], fontsize=7.9)
    ax_b.set_ylabel("Exact Multi-Token Accuracy (%)")
    ax_b.set_ylim(0, 132)
    ax_b.set_title("B. Exp 17F: Qwen2.5-7B Carry Kink & SwiGLU Cartridge Rescue", fontweight="bold", loc="left", fontsize=10.5)
    ax_b.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.5, framealpha=0.95)

    # ------------------------------------------------------------------
    # Panel C (Bottom-Left): Exp 17E Outer BPE Shell Bypass (n=2 seeds)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    by_v: dict[str, list[dict]] = {}
    for r in d17e["runs"]:
        by_v.setdefault(r["variant"], []).append(r)

    v_order = ["dense", "engram_frozen_ctrl", "engram_dense", "moe_learned", "engram_moe"]
    v_labels = ["Dense\n(Baseline)", "Engram-Frozen\n(Neg Ctrl)", "Engram-Dense\n(Learned L2)", "MoE-Learned\n(E=8, k=2)", "Engram-MoE\n(Hybrid)"]
    xc = np.arange(len(v_order))

    intact_means, intact_stds = [], []
    bypass_means, bypass_stds = [], []
    zero_means, eng_means = [], []
    for v in v_order:
        fins = [r["checkpoints"][-1] for r in sorted(by_v[v], key=lambda z: z["seed"])]
        ip = [f["lm_modes"]["intact_ppl"] for f in fins]
        zp = [f["lm_modes"]["attn_only_no_engram_ppl"] for f in fins]
        intact_means.append(statistics.mean(ip))
        intact_stds.append(statistics.stdev(ip))
        zero_means.append(statistics.mean(zp))
        if "attn_plus_engram_zero_mlp_ppl" in fins[0]["lm_modes"]:
            ep = [f["lm_modes"]["attn_plus_engram_zero_mlp_ppl"] for f in fins]
            rats = [z / e for z, e in zip(zp, ep)]
            bypass_means.append(statistics.mean(rats))
            bypass_stds.append(statistics.stdev(rats))
            eng_means.append(statistics.mean(ep))
        else:
            bypass_means.append(1.0)
            bypass_stds.append(0.0)
            eng_means.append(statistics.mean(zp))

    colors_c = ["#7f7f7f", "#bcbd22", "#1f77b4", "#9467bd", "#2ca02c"]
    bars_c = ax_c.bar(xc, bypass_means, yerr=bypass_stds, capsize=4, width=0.56, color=colors_c, edgecolor="black", linewidth=0.6, alpha=0.9)
    ax_c.axhline(1.0, color="#444444", linestyle=":", linewidth=1.2, label="No Bypass (1.0x)")
    for i, (b, bm, ip_m, ep_m) in enumerate(zip(bars_c, bypass_means, intact_means, eng_means)):
        ax_c.text(
            b.get_x() + b.get_width() / 2.0,
            bm + bypass_stds[i] + 0.08,
            f"{bm:.2f}x\n(PPL {ip_m:.1f})",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold" if v_order[i] in ("engram_dense", "engram_moe") else "normal",
        )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(v_labels, fontsize=8.3)
    ax_c.set_ylabel("Outer BPE Bypass Ratio\n(0%-MLP PPL / 0%-MLP+Engram PPL)")
    ax_c.set_ylim(0, 4.15)
    ax_c.set_title("C. Exp 17E (n=2, 100M): Learned L2 Engram Offloads Lexical ROM (2.0-2.8x vs. 0.96x Ctrl)", fontweight="bold", loc="left", fontsize=10.2)

    # ------------------------------------------------------------------
    # Panel D (Bottom-Right): Exp 17E Pure 0%-MLP / 0%-Engram C1a & C2 Physics
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    c1_m, c1_s, c2_m, c2_s = [], [], [], []
    for v in v_order:
        fins = [r["checkpoints"][-1] for r in sorted(by_v[v], key=lambda z: z["seed"])]
        c1 = [f["c1a_l64"] for f in fins]
        c2 = [f["c2_l64"] for f in fins]
        c1_m.append(statistics.mean(c1)); c1_s.append(statistics.stdev(c1))
        c2_m.append(statistics.mean(c2)); c2_s.append(statistics.stdev(c2))

    wd = 0.34
    ax_d.bar(xc - wd / 2, c1_m, yerr=c1_s, capsize=3.5, width=wd, label="0%-MLP C1a (L64 MSE, lower=better)", color="#1f77b4", edgecolor="black", linewidth=0.5, alpha=0.9)
    ax_d.bar(xc + wd / 2, c2_m, yerr=c2_s, capsize=3.5, width=wd, label="0%-MLP C2 LDS (L64 MSE, lower=better)", color="#ff7f0e", edgecolor="black", linewidth=0.5, alpha=0.9)
    ax_d.axhline(c1_m[0], color="#1f77b4", linestyle="--", alpha=0.45, linewidth=1.0)
    ax_d.axhline(c2_m[0], color="#ff7f0e", linestyle="--", alpha=0.45, linewidth=1.0)
    for i in range(len(v_order)):
        ax_d.text(xc[i] - wd / 2, c1_m[i] + c1_s[i] + 0.008, f"{c1_m[i]:.3f}", ha="center", va="bottom", fontsize=7.6, color="#124e78", fontweight="bold")
        ax_d.text(xc[i] + wd / 2, c2_m[i] + c2_s[i] + 0.008, f"{c2_m[i]:.3f}", ha="center", va="bottom", fontsize=7.6, color="#a84e00", fontweight="bold")
    ax_d.text(
        0.02, 0.94, "All 10/10 RowShuffle nulls = 1.029 ± 0.002",
        transform=ax_d.transAxes,
        ha="left", va="top",
        fontsize=7.6, style="italic", color="#444444",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f5f5f5", edgecolor="#cccccc"),
    )
    ax_d.set_xticks(xc)
    ax_d.set_xticklabels(v_labels, fontsize=7.9)
    ax_d.set_ylabel("Stripped 0%-MLP / 0%-Engram MSE (L=64)")
    ax_d.set_ylim(0, 0.39)
    ax_d.set_title("D. Exp 17E: Sparse MoE & Engram Sharpen Pure-Attention Physics", fontweight="bold", loc="left", fontsize=10.2)
    ax_d.legend(loc="upper right", frameon=True, fontsize=7.4, framealpha=0.95)

    fig.suptitle(
        "Phase VI: 4-Shell Arithmetic ALU, Hot-Swappable Carry Cartridge, & DeepSeek Engram Attention Purification",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
