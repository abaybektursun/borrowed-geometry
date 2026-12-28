#!/usr/bin/env python3
"""Render Publication Figure 12 (Phase VI-D — Exp 17K):
3-Cartridge Composable Hardware Computer (ALU_Sub + Hot-Swappable ROM_v1/v2 + Frozen ALU_Add)
& Instantaneous O(1) Counterfactual Knowledge Editing inside -19.34B-Stripped Qwen3-30B-A3B.

3-panel Swiss archival publication figure (300 DPI):
  - Panel A: 3-Cartridge Composable Scaling (Unplugged -> ALU_Sub -> Dual ALU (+ & -) -> Triple v1)
             proving two distinct tropical operators (+ Carry & - Borrow) + ROM compose simultaneously
             with ~0 pp cross-talk, 0 collateral on 1d Mul & WT2 PPL, and 0 retraining of Exp 17I modules.
  - Panel B: Instantaneous O(1) Counterfactual Knowledge Hot-Swap (ROM_v1 -> ROM_v2, 0 grad steps!)
             showing instant flip of direct recall AND 2-step Hybrid (+ and -) from v1 to v2 with ~0% stale leakage.
  - Panel C: 3 x 7 Lie-Trotter Output RMS (||Delta h||) Diagonal Hardware Isolation Heatmap (Log10 Scale).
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
    res_path = repo / "studies/borrowed_geometry/results/exp17k_triple_cartridge/summary.json"
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig12_exp17k_triple_cartridge_hotswap.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    s = json.loads(res_path.read_text(encoding="utf-8"))
    conds = s["conditions"]
    hybs = s["hybrids"]
    tomo = s["triple_tomography"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    fig = plt.figure(figsize=(18.4, 5.9), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.28, 1.05, 1.12], wspace=0.27, left=0.042, right=0.942, top=0.73, bottom=0.17)

    c_unplug = "#8E9AAF"
    c_sub = "#805AD5"
    c_dual = "#DD6B20"
    c_tri1 = "#2B6CB0"
    c_tri2 = "#1B8A5A"

    # ---- Panel A: 3-Cartridge Simultaneous Scaling (0 Joint Training!) ----
    axA = fig.add_subplot(gs[0, 0])
    a_metrics = [
        ("Sub Borrow\n(Unseen)", lambda ck: 100.0 * conds[ck]["sub_borrow"]),
        ("Add Carry\n(Frozen 17I)", lambda ck: 100.0 * conds[ck]["add_carry"]),
        ("ROM v1\n(Seen)", lambda ck: 100.0 * conds[ck]["rom_v1_seen"]),
        ("Hybrid v1\nROM→Add", lambda ck: 100.0 * hybs[ck]["v1_add"]["seen_tpl"]["hybrid_end2end_exact"]),
        ("Hybrid v1\nROM→Sub", lambda ck: 100.0 * hybs[ck]["v1_sub"]["seen_tpl"]["hybrid_end2end_exact"]),
        ("1d Mul\n(Hard Neg)", lambda ck: 100.0 * conds[ck]["mul_1d"]),
    ]
    xa = np.arange(len(a_metrics))
    wa = 0.20
    a_order = [
        ("cond0_unplugged", "Unplugged K32_sym", c_unplug),
        ("cond1_sub_only", "ALU_Sub Only (@L28..31)", c_sub),
        ("cond2_dual_alu", "Dual ALU (Sub + Frozen Add)", c_dual),
        ("cond3_triple_v1", "TRIPLE v1 (36 MB, 0 Joint Train!)", c_tri1),
    ]
    for idx, (ck, lbl, col) in enumerate(a_order):
        vals = [fn(ck) for _, fn in a_metrics]
        bars = axA.bar(xa + (idx - 1.5) * wa, vals, width=wa, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        if ck == "cond3_triple_v1":
            for b, v in zip(bars, vals):
                axA.text(b.get_x() + b.get_width() / 2.0, v + 1.8, f"{v:.0f}%", ha="center", va="bottom",
                         fontsize=7.3, fontweight="bold", color=c_tri1)

    ppl0 = conds["cond0_unplugged"]["wt2_ppl"]
    ppl3 = conds["cond3_triple_v1"]["wt2_ppl"]
    axA.text(0.98, 0.96, f"WT2 PPL: {ppl0:.2f} → {ppl3:.2f} ({ppl3 - ppl0:+.2f})\nUnplug max|Δlogit| = 0.0",
             transform=axA.transAxes, ha="right", va="top", fontsize=7.0, fontweight="bold", color="#1A202C",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#EDF2F7", edgecolor="#CBD5E0"))

    axA.set_xticks(xa)
    axA.set_xticklabels([m[0] for m in a_metrics], fontsize=7.6)
    axA.set_ylabel("Exact Multi-Token Match (%)")
    axA.set_ylim(0, 126)
    axA.grid(axis="y", linestyle=":", alpha=0.45)
    axA.set_title("A. 3-Cartridge Composable Scaling (+, −, ROM)", pad=40)
    axA.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=7.0, ncol=2, frameon=True, facecolor="white")

    # ---- Panel B: Instantaneous O(1) Counterfactual Hot-Swap (ROM_v1 -> ROM_v2, 0 Grad Steps!) ----
    axB = fig.add_subplot(gs[0, 1])
    b_metrics = [
        ("ROM v1\nRecall", lambda ck: 100.0 * conds[ck]["rom_v1_seen"]),
        ("Hybrid v1\n(+ / − avg)", lambda ck: 50.0 * (hybs[ck]["v1_add"]["seen_tpl"]["hybrid_end2end_exact"] + hybs[ck]["v1_sub"]["seen_tpl"]["hybrid_end2end_exact"])),
        ("ROM v2\n(New Facts)", lambda ck: 100.0 * conds[ck]["rom_v2_seen"]),
        ("Hybrid v2\nROM→Add", lambda ck: 100.0 * hybs[ck]["v2_add"]["seen_tpl"]["hybrid_end2end_exact"]),
        ("Hybrid v2\nROM→Sub", lambda ck: 100.0 * hybs[ck]["v2_sub"]["seen_tpl"]["hybrid_end2end_exact"]),
        ("Stale v1\nLeakage", lambda ck: 100.0 * conds[ck]["rom_v2_stale_v1_leakage"]),
    ]
    xb = np.arange(len(b_metrics))
    wb = 0.34
    v1_vals = [fn("cond3_triple_v1") for _, fn in b_metrics]
    v2_vals = [fn("cond4_triple_v2_hotswap") for _, fn in b_metrics]

    b1 = axB.bar(xb - wb / 2, v1_vals, width=wb, color=c_tri1, label="Before Swap: TRIPLE v1 (ROM_v1)", edgecolor="white")
    b2 = axB.bar(xb + wb / 2, v2_vals, width=wb, color=c_tri2, label="After O(1) Swap: TRIPLE v2 (ROM_v2, 0 grads!)", edgecolor="white")
    for idx, (bar, v) in enumerate(zip(b2, v2_vals)):
        if idx >= 2:
            axB.text(bar.get_x() + bar.get_width() / 2.0, v + 1.8, f"{v:.0f}%", ha="center", va="bottom",
                     fontsize=7.4, fontweight="bold", color=c_tri2 if idx < 5 else "#C53030")
    for idx in (0, 1, 5):
        bar = b1[idx]
        v = v1_vals[idx]
        axB.text(bar.get_x() + bar.get_width() / 2.0, v + 1.8, f"{v:.0f}%", ha="center", va="bottom",
                 fontsize=7.2, fontweight="bold", color=c_tri1)

    axB.axvline(1.5, color="#CBD5E0", linestyle="--", linewidth=1.1)
    axB.axvline(4.5, color="#FEB2B2", linestyle=":", linewidth=1.1)
    axB.set_xticks(xb)
    axB.set_xticklabels([m[0] for m in b_metrics], fontsize=7.5)
    axB.set_ylabel("Exact Match / Leakage (%)")
    axB.set_ylim(0, 122)
    axB.grid(axis="y", linestyle=":", alpha=0.45)
    axB.set_title("B. O(1) Hot-Swap Knowledge Edit (ROM_v1 → ROM_v2)", pad=40)
    axB.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=7.1, ncol=1, frameon=True, facecolor="white")

    # ---- Panel C: 3 x 7 Lie-Trotter Output RMS (||Delta h||) Selectivity Heatmap ----
    axC = fig.add_subplot(gs[0, 2])
    dom_order = [
        ("sub_borrow", "Sub\nBorrow"),
        ("novel_rom_v2", "Novel\nROM v2"),
        ("add_carry", "Add\nCarry"),
        ("mul_1d", "1d Mul\n(Neg)"),
        ("pure_logic", "Pure\nLogic"),
        ("native_trivia", "Native\nTrivia"),
        ("wikitext2", "WikiText\n-2"),
    ]
    row_order = [
        ("alu_sub", "ALU_Sub\n(@L28..31)"),
        ("rom_v2", "ROM_v2\n(@L32..35)"),
        ("alu_add", "ALU_Add\n(@L36..39)"),
    ]
    mat = np.zeros((3, 7), dtype=float)
    for r_i, (rk, _) in enumerate(row_order):
        for c_i, (dk, _) in enumerate(dom_order):
            mat[r_i, c_i] = float(tomo[rk][dk]["mean_delta_rms"])
    log_mat = np.log10(np.clip(mat, 1e-5, None))

    im = axC.imshow(log_mat, cmap="YlGnBu", aspect="auto", vmin=-4.0, vmax=-0.3)
    for r_i in range(3):
        for c_i in range(7):
            val = mat[r_i, c_i]
            txt = f"{val:.3f}" if val >= 0.01 else f"{val:.4f}"
            is_diag = (r_i == c_i)
            axC.text(c_i, r_i, txt, ha="center", va="center",
                     fontsize=6.9 if is_diag else 6.4,
                     fontweight="bold" if is_diag else "normal",
                     color="white" if log_mat[r_i, c_i] > -1.8 else "#1A202C")

    axC.set_xticks(np.arange(7))
    axC.set_xticklabels([d[1] for d in dom_order], fontsize=7.3)
    axC.set_yticks(np.arange(3))
    axC.set_yticklabels([r[1] for r in row_order], fontsize=7.7, fontweight="bold")
    cbar = fig.colorbar(im, ax=axC, fraction=0.046, pad=0.03)
    cbar.set_label("log10 Output RMS ||Δh||", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.2)

    sel = tomo["selectivity_summary"]
    sel_txt = (
        f"Diagonal Isolation: Sub/Add={sel['sub_vs_add_delta_ratio']:.0f}×, "
        f"Add/Sub={sel['add_vs_sub_delta_ratio']:.0f}×, "
        f"Sub/WT2={sel['sub_vs_wt2_delta_ratio']:.0f}×, "
        f"ROM/WT2={sel['rom_v2_vs_wt2_delta_ratio']:.0f}×"
    )
    axC.set_xlabel(sel_txt, fontsize=7.1, fontweight="bold", color="#2D3748", labelpad=8)
    axC.set_title("C. 3×7 Lie–Trotter Output RMS Isolation (All 3 Plugged)", pad=22)

    fig.suptitle(
        "Phase VI-D (Exp 17K): 3-Cartridge Composable Hardware Computer & Instantaneous O(1) Counterfactual Knowledge Hot-Swap",
        fontsize=11.8, fontweight="bold", y=0.965, color="#1A202C",
    )
    fig.text(
        0.5, 0.915,
        "-19.34B-Stripped Qwen3-30B-A3B (K32_sym, 22.4 GB) + 3 Independent 12.0 MB bf16 Cartridges (36.1 MB = 1,022× compression, 0 joint training, Frozen Exp 17I ALU_Add & ROM_v1)",
        ha="center", fontsize=8.5, color="#4A5568",
    )

    fig.savefig(out_path, dpi=300)
    print(f"Saved Publication Figure 12 -> {out_path}")


if __name__ == "__main__":
    main()
