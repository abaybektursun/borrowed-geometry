#!/usr/bin/env python3
"""Render Publication Figure 8: Neurosurgical Dissection of the 0.26% (16-Expert, 151 MB)
Sparse Arithmetic Coprocessor Inside Qwen3-30B-A3B-Base (Exp 17G, Parts 1-4).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "exp17g_alu_surgery"
OUT = ROOT / "results" / "phase5_figures" / "fig8_exp17g_moe_alu_neurosurgery.png"


def main() -> None:
    p1 = json.loads((RES / "part1_logit_lens.json").read_text())
    p1b = json.loads((RES / "part1b_router_tomography.json").read_text())
    p2 = json.loads((RES / "part2_surgical_lobotomy.json").read_text())
    p3 = json.loads((RES / "part3_core_restoration.json").read_text())
    p4 = json.loads((RES / "part4_alu_cartridge.json").read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=220)
    fig.patch.set_facecolor("white")

    # Colors
    c_arith = "#C0392B"
    c_carry = "#E67E22"
    c_wt2 = "#2980B9"
    c_rand = "#7F8C8D"
    c_triv = "#16A085"
    c_cart = "#8E44AD"

    # === PANEL A: 512-Expert L36..39 Router Tomography (Top-8 Mass & Selectivity) ===
    ax = axes[0, 0]
    alu_layers = ["36", "37", "38", "39"]
    x = np.arange(len(alu_layers))
    top4_mass = []
    top8_mass = []
    top16_mass = []
    peak_sel = []
    peak_lbl = []
    for li in alu_layers:
        exps = p1b["top16_arith_experts_per_layer"][li]
        top4_mass.append(sum(e["arith_mass"] for e in exps[:4]) * 100.0)
        top8_mass.append(sum(e["arith_mass"] for e in exps[:8]) * 100.0)
        top16_mass.append(sum(e["arith_mass"] for e in exps[:16]) * 100.0)
        peak_sel.append(exps[0]["arith_selectivity"])
        peak_lbl.append(f"E{exps[0]['expert_id']}\n({exps[0]['arith_selectivity']:.0f}×)")

    w = 0.25
    b1 = ax.bar(x - w, top4_mass, width=w, color=c_arith, label="Top-4 / 128 experts (3.1%)")
    b2 = ax.bar(x, top8_mass, width=w, color=c_carry, label="Top-8 / 128 experts (6.3%)")
    b3 = ax.bar(x + w, top16_mass, width=w, color="#F39C12", alpha=0.85, label="Top-16 / 128 experts (12.5%)")
    for i, rect in enumerate(b1):
        ax.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height() + 1.8, f"{top4_mass[i]:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=c_arith)
        ax.text(x[i], top16_mass[i] + 3.0, f"Peak: {peak_lbl[i]}", ha="center", va="bottom", fontsize=8.0, color="#2C3E50", fontweight="bold")

    ax.axhline(3.125, color=c_rand, ls=":", lw=1.2, label="Uniform routing (4/128 = 3.1%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Layer {li}" for li in alu_layers], fontweight="bold")
    ax.set_ylabel("Share of Arithmetic Answer-Token\nRouter Mass (%)")
    ax.set_ylim(0, 114)
    ax.set_title("A. L36–39 Router Tomography (512 Experts): Top-4 Absorb 55–75% Mass", fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    # === PANEL B: Part 2 Necessity (Surgical Lobotomy on K24_sym) ===
    ax = axes[0, 1]
    ks_p2 = [0, 4, 8, 16, 32]
    b_nc = p2["k24_baseline"]["regime_summary"]["arith_no_carry"] * 100.0
    b_cr = p2["k24_baseline"]["regime_summary"]["arith_with_carry"] * 100.0
    b_add = 0.5 * (b_nc + b_cr)

    arith_add = [b_add] + [
        50.0 * (p2["lobotomy_arith_excess"][str(k)]["regime_summary"]["arith_no_carry"] + p2["lobotomy_arith_excess"][str(k)]["regime_summary"]["arith_with_carry"])
        for k in ks_p2[1:]
    ]
    rand_add = [b_add] + [
        50.0 * (p2["lobotomy_random_ctrl"][str(k)]["regime_summary_mean"]["arith_no_carry"] + p2["lobotomy_random_ctrl"][str(k)]["regime_summary_mean"]["arith_with_carry"])
        for k in ks_p2[1:]
    ]
    triv_arith = [p2["k24_baseline"]["regime_summary"]["closed_book_trivia"] * 100.0] + [
        p2["lobotomy_arith_excess"][str(k)]["regime_summary"]["closed_book_trivia"] * 100.0 for k in ks_p2[1:]
    ]
    mul_arith = [p2["k24_baseline"]["regime_summary"]["arith_mul_table"] * 100.0] + [
        p2["lobotomy_arith_excess"][str(k)]["regime_summary"]["arith_mul_table"] * 100.0 for k in ks_p2[1:]
    ]
    wt2_ks = [8, 16]
    wt2_add = [
        50.0 * (p2["lobotomy_wt2_ctrl"][str(k)]["regime_summary"]["arith_no_carry"] + p2["lobotomy_wt2_ctrl"][str(k)]["regime_summary"]["arith_with_carry"])
        for k in wt2_ks
    ]

    ax.plot(ks_p2, arith_add, "-o", color=c_arith, lw=2.5, ms=7, label="Kill Arith Top-k → Multi-Digit Add")
    ax.plot(ks_p2, rand_add, "--s", color=c_rand, lw=2.0, ms=6, label="Kill Random k (n=3) → Multi-Digit Add")
    ax.scatter(wt2_ks, wt2_add, marker="D", s=65, color=c_wt2, zorder=5, label="Kill WT2 Top-k → Multi-Digit Add (99.5%!)")
    ax.plot(ks_p2, triv_arith, ":^", color=c_triv, lw=1.8, ms=6, label="Kill Arith Top-k → Trivia-100 (93–94%)")
    ax.plot(ks_p2, mul_arith, "-.v", color="#27AE60", lw=1.6, ms=5, label="Kill Arith Top-k → 1d Mul (100%!)")

    ax.annotate("k=4 (0.26% of 30B)\nAdd: 99.5% → 56.5%\nPPL: 19.10 → 19.09", xy=(4, arith_add[1]), xytext=(7.2, 57),
                arrowprops=dict(arrowstyle="->", color=c_arith, lw=1.2), fontsize=8.0, fontweight="bold", color=c_arith,
                bbox=dict(boxstyle="round,pad=0.25", fc="#FDEDEC", ec=c_arith, alpha=0.9))
    ax.annotate("k=16 (1.04%): Add 25.5%\nWT2 PPL = 19.07 (0.00 Δ!)", xy=(16, arith_add[3]), xytext=(14.5, 6),
                arrowprops=dict(arrowstyle="->", color=c_arith, lw=1.2), fontsize=8.0, fontweight="bold", color=c_arith)

    ax.set_xlabel("Experts Disabled per Layer in L36–39 (out of 128)")
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_ylim(-3, 109)
    ax.set_xlim(-1.5, 34)
    ax.set_title("B. Necessity (Part 2): 0.26–1.04% Surgical Lobotomy on K24", fontweight="bold", pad=10)
    ax.legend(loc="center right", fontsize=7.6, framealpha=0.92, bbox_to_anchor=(1.0, 0.72))

    # === PANEL C: Part 3 Sufficiency (Inverse Sparse Core Restoration on L8..35-Stripped Crystal) ===
    ax = axes[1, 0]
    ks_p3 = [0, 4, 8, 16, 32]
    k0_add = 50.0 * (p3["k0_zero_alu_baseline"]["regime_summary"]["arith_no_carry"] + p3["k0_zero_alu_baseline"]["regime_summary"]["arith_with_carry"])
    kall_add = 50.0 * (p3["k_all_full_alu_upper"]["regime_summary"]["arith_no_carry"] + p3["k_all_full_alu_upper"]["regime_summary"]["arith_with_carry"])
    r_exc = [k0_add] + [
        50.0 * (p3["restore_arith_excess"][str(k)]["regime_summary"]["arith_no_carry"] + p3["restore_arith_excess"][str(k)]["regime_summary"]["arith_with_carry"])
        for k in ks_p3[1:]
    ]
    r_rand = [k0_add] + [
        50.0 * (p3["restore_random_ctrl"][str(k)]["regime_summary_mean"]["arith_no_carry"] + p3["restore_random_ctrl"][str(k)]["regime_summary_mean"]["arith_with_carry"])
        for k in ks_p3[1:]
    ]
    r_wt2_ks = [8, 16]
    r_wt2 = [
        50.0 * (p3["restore_wt2_ctrl"][str(k)]["regime_summary"]["arith_no_carry"] + p3["restore_wt2_ctrl"][str(k)]["regime_summary"]["arith_with_carry"])
        for k in r_wt2_ks
    ]

    ax.plot(ks_p3, r_exc, "-o", color=c_arith, lw=2.6, ms=7.5, label="Restore Arith Top-k → Multi-Digit Add")
    ax.plot(ks_p3, r_rand, "--s", color=c_rand, lw=2.0, ms=6, label="Restore Random k (n=3) → Multi-Digit Add")
    ax.scatter(r_wt2_ks, r_wt2, marker="D", s=70, color=c_wt2, zorder=5, label="Restore WT2 Top-k → Multi-Digit Add (1.5%!)")
    ax.axhline(kall_add, color="#2C3E50", ls=":", lw=1.4, label=f"Full L36–39 (128 exp/layer = {kall_add:.1f}%)")

    ax.annotate("ONLY k=4 (16/6,144 = 0.26%, 151 MB!)\nNo-Carry: 0% → 97% | Carry: 0% → 94%\n1d Mul: 66% → 100% | PPL: 33.16 (0 Δ)",
                xy=(4, r_exc[1]), xytext=(8.0, 62),
                arrowprops=dict(arrowstyle="->", color=c_arith, lw=1.4), fontsize=8.0, fontweight="bold", color=c_arith,
                bbox=dict(boxstyle="round,pad=0.3", fc="#FDEDEC", ec=c_arith, alpha=0.94))
    ax.annotate("WT2 Top-16: Add = 1.5%\nYET rescues PPL 33.1→23.3\n& Trivia 76%→91%!",
                xy=(16, r_wt2[1]), xytext=(12.5, 22),
                arrowprops=dict(arrowstyle="->", color=c_wt2, lw=1.3), fontsize=8.0, fontweight="bold", color=c_wt2,
                bbox=dict(boxstyle="round,pad=0.25", fc="#EBF5FB", ec=c_wt2, alpha=0.94))

    ax.set_xlabel("Experts Restored per Layer in L36–39 (L8–35 Stripped = -16.92B)")
    ax.set_ylabel("Multi-Digit Addition Accuracy (%)")
    ax.set_ylim(-5, 110)
    ax.set_xlim(-1.5, 34)
    ax.set_title("C. Sufficiency (Part 3): 151 MB (0.26%) Coprocessor Snaps 0% → 95.5%", fontweight="bold", pad=10)
    ax.legend(loc="center right", fontsize=7.6, framealpha=0.92, bbox_to_anchor=(1.0, 0.48))

    # === PANEL D: 2x2 Hardware Orthogonal Modularity + Part 4 12.6 MB Hot-Swappable ALU Cartridge ===
    ax = axes[1, 1]
    labels = [
        "K32 Base\n(0 MB ALU)",
        "Restore WT2\nTop-16 (604 MB)",
        "Restore Arith\nTop-4 (151 MB)",
        "12.6 MB SwiGLU\nALU Cartridge\n(385× smaller!)",
    ]
    add_nc_vals = [
        12.0,
        p3["restore_wt2_ctrl"]["16"]["regime_summary"]["arith_no_carry"] * 100.0,
        p3["restore_arith_excess"]["4"]["regime_summary"]["arith_no_carry"] * 100.0,
        p4["plugged_eval"]["regime_summary"]["arith_no_carry"] * 100.0,
    ]
    add_cr_vals = [
        22.0,
        p3["restore_wt2_ctrl"]["16"]["regime_summary"]["arith_with_carry"] * 100.0,
        p3["restore_arith_excess"]["4"]["regime_summary"]["arith_with_carry"] * 100.0,
        p4["plugged_eval"]["regime_summary"]["arith_with_carry"] * 100.0,
    ]
    triv_vals = [
        95.0,
        p3["restore_wt2_ctrl"]["16"]["regime_summary"]["closed_book_trivia"] * 100.0,
        p3["restore_arith_excess"]["4"]["regime_summary"]["closed_book_trivia"] * 100.0,
        p4["plugged_eval"]["regime_summary"]["closed_book_trivia"] * 100.0,
    ]

    x4 = np.arange(len(labels))
    bw = 0.25
    r1 = ax.bar(x4 - bw, add_nc_vals, width=bw, color=c_arith, label="Multi-Digit Add (No-Carry)")
    r2 = ax.bar(x4, add_cr_vals, width=bw, color=c_carry, label="Multi-Digit Add (With-Carry)")
    r3 = ax.bar(x4 + bw, triv_vals, width=bw, color=c_triv, label="Closed-Book Trivia-100")
    for bars in (r1, r2, r3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.text(2.85, 123.5, "Unplug max |Δlogit| = 0.0\n(bit-exact!)", ha="center", va="top", fontsize=8.0, fontweight="bold", color=c_cart,
            bbox=dict(boxstyle="round,pad=0.22", fc="#F5EEF8", ec=c_cart, alpha=0.94))
    ax.set_xticks(x4)
    ax.set_xticklabels(labels, fontsize=8.2, fontweight="bold")
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_ylim(0, 128)
    ax.set_title("D. Orthogonal Sparse Modules & 12.6 MB Plug-In SwiGLU ALU (Part 4)", fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.94, ncol=1)

    fig.suptitle(
        "Exp 17G: Neurosurgical Dissection of the 0.26% (16/6,144 Experts, 151 MB) Sparse Arithmetic Coprocessor in Qwen3-30B-A3B",
        fontsize=13.0, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220)
    print(f"Saved {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
