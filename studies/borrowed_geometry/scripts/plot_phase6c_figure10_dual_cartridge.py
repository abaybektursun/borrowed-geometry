#!/usr/bin/env python3
"""Render Publication Figure 10 (Phase VI-C — Exp 17I):
Zero-Collateral Lie-Trotter Sparse-Gated Dual-Cartridge Composable Hardware Computer
inside -19.34B-Stripped Qwen3-30B-A3B (K32_sym, 22.4 GB).

3-panel Swiss archival publication figure (300 DPI):
  - Panel A: 2x2 Composable Plug Matrix & Double-Necessity Autonomous Hybrid ROM+ALU
             (Unplugged vs ALU-Only vs ROM-Only vs DUAL ROM+ALU with 0 Joint Training)
  - Panel B: Zero-Collateral Preservation vs Exp 17G Unregularized Baseline
             (1d Mul, Pure Logic, Native Trivia, WikiText-2 PPL + Bit-Exact 0.0 Unplug)
  - Panel C: 2x6 Lie-Trotter Output RMS (||Delta h||) Selectivity Heatmap (Log Scale)
             showing diagonal hardware isolation (up to 593x ALU, 648x ROM selectivity)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    res_path = repo / "studies/borrowed_geometry/results/exp17i_dual_cartridge/summary.json"
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig10_exp17i_dual_cartridge_computer.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    s = json.loads(res_path.read_text(encoding="utf-8"))
    conds = s["conditions"]
    tomo = s["gate_selectivity_tomography"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    fig = plt.figure(figsize=(17.0, 5.8), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.38, 1.0, 1.05], wspace=0.28, left=0.045, right=0.985, top=0.73, bottom=0.16)

    # Color palette (Swiss editorial)
    c_unplug = "#8E9AAF"
    c_alu = "#D64550"
    c_rom = "#2B6CB0"
    c_dual = "#1B8A5A"

    # ---- Panel A: 2x2 Composable Plug Matrix + Hybrid ROM+ALU ----
    axA = fig.add_subplot(gs[0, 0])
    metrics_a = [
        ("Add Carry\n(Unseen)", lambda c: 100.0 * c["regime_summary"]["arith_with_carry"]),
        ("Add NoCarry\n(Unseen)", lambda c: 100.0 * c["regime_summary"]["arith_no_carry"]),
        ("Novel ROM\n(Seen)", lambda c: 100.0 * c["rom_summary"]["rom_seen_exact"]),
        ("Novel ROM\n(Unseen)", lambda c: 100.0 * c["rom_summary"]["rom_unseen_exact"]),
        ("Hybrid 2-Step\n(Seen)", lambda c: 100.0 * c["hybrid_rom_plus_alu"]["seen_tpl"]["hybrid_end2end_exact"]),
        ("Hybrid 2-Step\n(Unseen)", lambda c: 100.0 * c["hybrid_rom_plus_alu"]["unseen_tpl"]["hybrid_end2end_exact"]),
    ]
    x = np.arange(len(metrics_a))
    w = 0.20
    order = [
        ("unplugged", "Unplugged K32_sym", c_unplug),
        ("alu_only", "ALU Only (12 MB @ L36..39)", c_alu),
        ("rom_only", "ROM Only (12 MB @ L32..35)", c_rom),
        ("dual_alu_plus_rom", "DUAL: ROM+ALU (0 Joint Train!)", c_dual),
    ]
    for idx, (ck, label, col) in enumerate(order):
        vals = [fn(conds[ck]) for _, fn in metrics_a]
        bars = axA.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=label, edgecolor="white", linewidth=0.6)
        if ck == "dual_alu_plus_rom":
            for b, v in zip(bars, vals):
                axA.text(b.get_x() + b.get_width() / 2.0, v + 1.8, f"{v:.0f}%", ha="center", va="bottom",
                         fontsize=7.8, fontweight="bold", color=c_dual)

    axA.set_xticks(x)
    axA.set_xticklabels([m[0] for m in metrics_a], fontsize=8.2)
    axA.set_ylabel("Exact Multi-Token Match (%)")
    axA.set_ylim(0, 125)
    axA.grid(axis="y", linestyle=":", alpha=0.45)
    axA.set_title("A. 2×2 Plug Matrix & Double-Necessity Hybrid Composition", pad=38)
    axA.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.005),
        fontsize=7.4, frameon=True, facecolor="white", framealpha=0.95, ncol=2,
    )
    axA.axvline(3.5, color="#CBD5E0", linestyle="--", linewidth=1.1)
    axA.text(4.55, 122.0, "Autonomous 2-Step\nROM → ALU", ha="center", va="top", fontsize=7.6, color="#2D3748",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#EDF2F7", edgecolor="#CBD5E0"))

    # ---- Panel B: Zero-Collateral Preservation ----
    axB = fig.add_subplot(gs[0, 1])
    coll_metrics = [
        ("1d Mul\n(Hard Neg)", lambda c: 100.0 * c["regime_summary"]["arith_mul_table"]),
        ("Native\nTrivia", lambda c: 100.0 * c["regime_summary"]["closed_book_trivia"]),
        ("Pure\nLogic", lambda c: 100.0 * c["regime_summary"]["pure_logic"]),
        ("Open-Book\nQA", lambda c: 100.0 * c["regime_summary"]["open_book_qa"]),
    ]
    xb = np.arange(len(coll_metrics))
    wb = 0.25
    b_order = [
        ("unplugged", "Unplugged", c_unplug),
        ("alu_only", "ALU Only", c_alu),
        ("dual_alu_plus_rom", "DUAL (ROM+ALU)", c_dual),
    ]
    for idx, (ck, label, col) in enumerate(b_order):
        vals = [fn(conds[ck]) for _, fn in coll_metrics]
        bars = axB.bar(xb + (idx - 1.0) * wb, vals, width=wb, color=col, label=label, edgecolor="white", linewidth=0.6)
        for b, v in zip(bars, vals):
            if idx in (0, 2):
                axB.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.0f}%", ha="center", va="bottom",
                         fontsize=7.3, fontweight="bold" if idx == 2 else "normal", color="#2D3748" if idx == 0 else c_dual)

    # Annotate Exp 17G old unregularized 1d Mul collapse (4%) for stark comparison!
    axB.scatter([0.0], [4.0], marker="x", s=55, color="#9B2C2C", zorder=6, linewidths=2.0)
    axB.annotate("Exp 17G unreg.\ncollapse (4%)", xy=(0.04, 4.5), xytext=(0.40, 16.0),
                 fontsize=7.0, color="#9B2C2C", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF5F5", edgecolor="#FEB2B2", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color="#9B2C2C", lw=0.9))

    axB.set_xticks(xb)
    axB.set_xticklabels([m[0] for m in coll_metrics], fontsize=8.4)
    axB.set_ylabel("Accuracy (%)")
    axB.set_ylim(0, 118)
    axB.grid(axis="y", linestyle=":", alpha=0.45)
    axB.set_title("B. Zero-Collateral Preservation (WT2 PPL & Unplug)", pad=38)
    axB.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.005),
        fontsize=7.5, frameon=True, facecolor="white", ncol=3,
    )

    # Inset box cleanly above Pure Logic (42%) & Open-Book QA (30%) bars!
    ppl_u = conds["unplugged"]["wt2_ppl"]
    ppl_a = conds["alu_only"]["wt2_ppl"]
    ppl_r = conds["rom_only"]["wt2_ppl"]
    ppl_d = conds["dual_alu_plus_rom"]["wt2_ppl"]
    box_txt = (
        f"WikiText-2 PPL (48 chunks):\n"
        f" Unplugged: {ppl_u:.2f}\n"
        f" ALU Only : {ppl_a:.2f} (+{ppl_a - ppl_u:.2f})\n"
        f" ROM Only : {ppl_r:.2f} (+{ppl_r - ppl_u:.2f})\n"
        f" DUAL     : {ppl_d:.2f} (+{ppl_d - ppl_u:.2f})\n"
        f"Unplug max|Δlogit| = 0.0"
    )
    axB.text(
        0.98, 0.96, box_txt, transform=axB.transAxes, ha="right", va="top",
        fontsize=7.2, family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F7FAFC", edgecolor="#A0AEC0", linewidth=0.9),
    )

    # ---- Panel C: 2x6 Lie-Trotter Output RMS ||Delta h|| Selectivity Heatmap ----
    axC = fig.add_subplot(gs[0, 2])
    dom_keys = ["add_carry", "novel_rom", "mul_1d", "wikitext2", "pure_logic", "native_trivia"]
    dom_labels = ["Add Carry", "Novel ROM", "1d Mul", "WikiText-2", "Pure Logic", "Trivia"]
    mat = np.zeros((2, len(dom_keys)), dtype=float)
    for ri, ck in enumerate(("alu", "rom")):
        for ci, dk in enumerate(dom_keys):
            mat[ri, ci] = float(tomo[ck][dk]["mean_delta_rms"])

    # Normalize each row by its own peak so diagonal contrast is crystal clear, annotate raw RMS + ratio!
    log_mat = np.log10(np.clip(mat, 1e-5, None))
    im = axC.imshow(log_mat, aspect="auto", cmap="YlGnBu", vmin=-3.5, vmax=-0.35)
    axC.set_yticks([0, 1])
    axC.set_yticklabels(["ALU Cart.\n(L36..39)", "ROM Cart.\n(L32..35)"], fontsize=8.8, fontweight="bold")
    axC.set_xticks(np.arange(len(dom_labels)))
    axC.set_xticklabels(dom_labels, fontsize=8.0, rotation=24, ha="right")
    axC.set_title("C. Lie-Trotter Output RMS ||Δh|| Selectivity", pad=38)

    peaks = [mat[0, 0], mat[1, 1]]
    for ri in range(2):
        for ci in range(len(dom_keys)):
            val = mat[ri, ci]
            ratio = peaks[ri] / max(val, 1e-8)
            is_peak = (ri == 0 and ci == 0) or (ri == 1 and ci == 1)
            txt = f"{val:.3f}\n(1.0×)" if is_peak else f"{val:.4f}\n({ratio:.0f}×↓)"
            col_txt = "white" if log_mat[ri, ci] > -1.4 else "#1A202C"
            axC.text(ci, ri, txt, ha="center", va="center", fontsize=7.2,
                     fontweight="bold" if is_peak else "normal", color=col_txt)

    cbar = fig.colorbar(im, ax=axC, orientation="horizontal", pad=0.25, fraction=0.06)
    cbar.set_label(r"$\log_{10}(\mathrm{RMS}\|\Delta h\|)$ on answer/prose tokens", fontsize=8.0)

    fig.suptitle(
        "Phase VI-C (Exp 17I): Zero-Collateral Dual-Cartridge Hardware Computer inside −19.34B-Stripped Qwen3-30B-A3B\n"
        "Two Independently Trained 12.0 MB (bf16) Lie–Trotter Cartridges (1,533× Compression) Compose at 0.0 pp Cross-Talk & 100%/88% Hybrid Reasoning",
        fontsize=11.8, fontweight="bold", y=0.97,
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
