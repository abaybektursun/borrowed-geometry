#!/usr/bin/env python3
"""Render Publication Figure 13 (Phase IX — Exp 17L):
Third-Party Biological Protein LLMs (Salesforce ProGen2 vs. ProtGPT2 vs. ESM-2),
In-the-Wild Shift-Equivariance Necessity & Causal MLP Rescue, Native Protein-LLM Quadrotor Flight,
and Exact Universal Operator Gauge-Group Dissection (O(d)xR_+ vs Zero-Shear O(r)xD_+ vs GL(d) Ridge).

3-panel Swiss archival publication figure (300 DPI):
  - Panel A: In-the-Wild Biological Protein Axiom Triple (~700M matched scale + ProGen2 scaling, 0% MLPs):
             Salesforce ProGen2 (151M / 764M [32-AA] / 2.7B, Causal+RoPE) monotonically crystallizes
             continuous physics (0.51 -> 0.47 [0.28 on L0..7] -> 0.28 vs RowShuffle ~1.00), while
             ProtGPT2-738M (Causal+AbsPE) and ESM-2-650M (MLM+RoPE) fail completely at 0%-MLP!
  - Panel B: Causal MLP Restoration on Third-Party Biological Protein LLM (ProtGPT2-738M, Causal+AbsPE):
             0%-MLP fails across no_pe/native_pe/shuffled_pe (~1.00-1.05); restoring ONLY L0..1 MLPs
             unlocks lag-1 C2 (0.999 -> 0.364, -64%); restoring all MLPs unlocks C1a (0.399) & Shuf-P2 (0.332)!
  - Panel C: Exact Universal Operator Gauge-Group Dissection (2 MB 0-SGD Feynman v2 -> Qwen2.5-7B arm2link)
             & Third-Party Protein-LLM Robotics Flight: Zero-Shear O(r)xD_+ (kappa(Q*)=1, err=3.3e-14)
             recovers +56% of R^2_out (0.449->0.716) & cuts arm2link RMSE in half (1.49->0.80, 5% cr)
             vs Matched-Spectrum Haar Null O(r)_randxD_+ (1.50) & RowShuffle (1.78), while GL(d) Ridge
             hits 0.40 (beating Native Qwen2.5-7B 0.42!). Inset: ProGen2-medium (32-AA) native 0%-MLP
             quad2d flight = 0.0472 m (beats FF-RLS 0.0513 m!) & Feynman->ProGen2-med IsoProc = 0.598 m (0% cr).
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
    res_dir = repo / "studies/borrowed_geometry/results/exp17l_thirdparty_protein_and_gauge"
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig13_exp17l_thirdparty_protein_and_gauge.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    p1 = json.loads((res_dir / "phase1_summary.json").read_text(encoding="utf-8"))["models"]
    pg_clean = json.loads((res_dir / "phase1_protein_axiom_triple/protgpt2_738m.json").read_text(encoding="utf-8"))
    p3 = json.loads((res_dir / "phase3_summary.json").read_text(encoding="utf-8"))["pairs"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    fig = plt.figure(figsize=(18.4, 6.1), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.18, 1.04, 1.28], wspace=0.26, left=0.042, right=0.985, top=0.73, bottom=0.18)

    # ---- Panel A: In-the-Wild Biological Protein Axiom Triple (0% MLPs) ----
    axA = fig.add_subplot(gs[0, 0])
    a_rows = [
        ("ProGen2-151M\n(Causal+RoPE\n32-AA)", float(p1["progen2_small"]["c1a_best_l64"]), float(p1["progen2_small"]["c2_best"]["eval_l64"]), float(p1["progen2_small"]["c1a_row_shuffle_l64"])),
        ("ProGen2-764M\n(Causal+RoPE\n32-AA)", float(p1["progen2_medium"]["c1a_best_l64"]), float(p1["progen2_medium"]["c2_b1_full"]["eval_l64"]), float(p1["progen2_medium"]["c1a_row_shuffle_l64"])),
        ("ProGen2-2.7B\n(Causal+RoPE\nL19..26 β=2)", float(p1["progen2_large"]["c1a_best_l64"]), float(p1["progen2_large"]["c2_best"]["eval_l64"]), float(p1["progen2_large"]["c1a_row_shuffle_l64"])),
        ("ProtGPT2-738M\n(Causal+AbsPE\n0%-MLP)", float(pg_clean["conditions"]["native_pe_0mlp"]["c1a"]["eval_l64"]), float(pg_clean["conditions"]["native_pe_0mlp"]["c2"]["eval_l64"]), float(pg_clean["conditions"]["shuffled_pe_0mlp"]["c1a"]["eval_l64"])),
        ("ESM-2-650M\n(MLM+RoPE\nExp 17D)", 0.999, 0.998, 1.030),
    ]
    xa = np.arange(len(a_rows))
    wa = 0.26
    c1a_v = [r[1] for r in a_rows]
    c2_v = [r[2] for r in a_rows]
    rs_v = [r[3] for r in a_rows]

    b1 = axA.bar(xa - wa, c1a_v, width=wa, color="#1B8A5A", label="0%-MLP C1a (L64)", edgecolor="white")
    b2 = axA.bar(xa, c2_v, width=wa, color="#2B6CB0", label="0%-MLP C2 (L64)", edgecolor="white")
    axA.bar(xa + wa, rs_v, width=wa, color="#CBD5E0", label="RowShuffle / Shuf-PE Null", edgecolor="white")

    for i, (bar, v) in enumerate(zip(b1, c1a_v)):
        axA.text(bar.get_x() + bar.get_width() / 2.0, v + 0.02, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=7.1, fontweight="bold", color="#1B8A5A" if v < 0.55 else "#C53030")
    for bar, v in zip(b2, c2_v):
        if v < 0.70:
            axA.text(bar.get_x() + bar.get_width() / 2.0, v + 0.02, f"{v:.2f}", ha="center", va="bottom",
                     fontsize=6.8, fontweight="bold", color="#2B6CB0")

    axA.axvline(2.5, color="#CBD5E0", linestyle="--", linewidth=1.1)
    axA.axhline(1.0, color="#A0AEC0", linestyle=":", linewidth=0.9)
    axA.text(1.0, 1.28, "Causal + RoPE\n(Monotonic Crystallization!)", ha="center", va="top", fontsize=7.2,
             fontweight="bold", color="#1B8A5A", bbox=dict(boxstyle="round,pad=0.22", facecolor="#E6FFFA", edgecolor="#81E6D9"))
    axA.text(3.5, 1.28, "Abs-PE / MLM\n(Total 0%-MLP Fail)", ha="center", va="top", fontsize=7.2,
             fontweight="bold", color="#C53030", bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F5", edgecolor="#FEB2B2"))

    axA.set_xticks(xa)
    axA.set_xticklabels([r[0] for r in a_rows], fontsize=7.1)
    axA.set_ylabel("Held-Out 4× OOD L64 MSE (Lower = Better)")
    axA.set_ylim(0, 1.34)
    axA.grid(axis="y", linestyle=":", alpha=0.45)
    axA.set_title("A. Third-Party Biological Protein Axiom Triple (0% MLPs)", pad=36)
    axA.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=7.1, ncol=3, frameon=True, facecolor="white")

    # ---- Panel B: Causal MLP Restoration on Third-Party ProtGPT2-738M (Abs-PE Proteins) ----
    axB = fig.add_subplot(gs[0, 1])
    pgc = pg_clean["conditions"]
    b_rows = [
        ("0%-MLP\n(No PE)", pgc["no_pe_0mlp"]["c1a"]["eval_l64"], pgc["no_pe_0mlp"]["c2"]["eval_l64"], pgc["no_pe_0mlp"]["shuf_p2"]["eval_l64"]),
        ("0%-MLP\n(Native wpe)", pgc["native_pe_0mlp"]["c1a"]["eval_l64"], pgc["native_pe_0mlp"]["c2"]["eval_l64"], pgc["native_pe_0mlp"]["shuf_p2"]["eval_l64"]),
        ("Keep L0..1\nMLPs Only", pgc["native_pe_keep_L0_1_mlp"]["c1a"]["eval_l64"], pgc["native_pe_keep_L0_1_mlp"]["c2"]["eval_l64"], pgc["native_pe_keep_L0_1_mlp"]["shuf_p2"]["eval_l64"]),
        ("Intact\n(All 36 MLPs)", pgc["native_pe_intact_all_mlp"]["c1a"]["eval_l64"], pgc["native_pe_intact_all_mlp"]["c2"]["eval_l64"], pgc["native_pe_intact_all_mlp"]["shuf_p2"]["eval_l64"]),
    ]
    xb = np.arange(len(b_rows))
    wb = 0.25
    bc1 = axB.bar(xb - wb, [r[1] for r in b_rows], width=wb, color="#1B8A5A", label="C1a (L64)", edgecolor="white")
    bc2 = axB.bar(xb, [r[2] for r in b_rows], width=wb, color="#2B6CB0", label="C2 (L64)", edgecolor="white")
    bp2 = axB.bar(xb + wb, [r[3] for r in b_rows], width=wb, color="#DD6B20", label="Shuf-P2 Lorenz-63", edgecolor="white")

    # Annotate causal rescues cleanly (no overlap with adjacent bars!)
    axB.text(2.0, b_rows[2][2] + 0.025, f"{b_rows[2][2]:.2f}", ha="center", va="bottom",
             fontsize=7.0, fontweight="bold", color="#2B6CB0",
             bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.85))
    axB.annotate(
        "L0..1 unlocks C2 (−64%!)", xy=(2.0, b_rows[2][2] + 0.09), xytext=(2.82, 0.84),
        ha="center", va="center", fontsize=6.9, fontweight="bold", color="#2B6CB0",
        arrowprops=dict(arrowstyle="->", color="#2B6CB0", lw=0.9, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#EBF8FF", edgecolor="#90CDF4"),
    )
    axB.text(3.0 - wb, b_rows[3][1] + 0.025, f"{b_rows[3][1]:.2f}", ha="center", va="bottom",
             fontsize=7.0, fontweight="bold", color="#1B8A5A")
    axB.text(3.0, b_rows[3][2] + 0.025, f"{b_rows[3][2]:.2f}", ha="center", va="bottom",
             fontsize=7.0, fontweight="bold", color="#2B6CB0")
    axB.text(3.0 + wb, b_rows[3][3] + 0.025, f"{b_rows[3][3]:.2f}", ha="center", va="bottom",
             fontsize=7.0, fontweight="bold", color="#C05621")

    axB.axhline(1.0, color="#A0AEC0", linestyle=":", linewidth=0.9)
    axB.set_xticks(xb)
    axB.set_xticklabels([r[0] for r in b_rows], fontsize=7.6)
    axB.set_ylabel("Held-Out L64 MSE (Lower = Better)")
    axB.set_ylim(0, 1.24)
    axB.grid(axis="y", linestyle=":", alpha=0.45)
    axB.set_title("B. ProtGPT2-738M: Early MLPs Decode Abs-PE Offsets", pad=36)
    axB.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=7.2, ncol=3, frameon=True, facecolor="white")

    # ---- Panel C: Exact Universal Gauge Group (Feynman v2 -> Qwen2.5-7B arm2link) + Protein-LLM Flight ----
    axC = fig.add_subplot(gs[0, 2])
    fq = p3["feynman_v2_to_qwen25_7b"]
    fq_arm = fq["envs"]["arm2link"]
    fq_g = fq["gauge_diagnostics"]
    fp_med = p3["feynman_v2_to_progen2_medium"]["envs"]["quad2d"]

    c_bars = [
        ("Native\nQwen2.5", fq_arm["native_target"]["post_shock_rmse"], fq_arm["native_target"]["crash_rate"], "#2D3748", "Ceiling"),
        ("GL(d) Ridge\n(R²=0.93)", fq_arm["zeroshot_ridge"]["post_shock_rmse"], fq_arm["zeroshot_ridge"]["crash_rate"], "#2B6CB0", "Beats Native!"),
        ("Zero-Shear\nO(r)×D_+\n(R²=0.72)", fq_arm["zeroshot_sw_orth"]["post_shock_rmse"], fq_arm["zeroshot_sw_orth"]["crash_rate"], "#1B8A5A", "κ(Q*)=1!"),
        ("SW Both\n(0 W_bus)", fq_arm["zeroshot_sw_both"]["post_shock_rmse"], fq_arm["zeroshot_sw_both"]["crash_rate"], "#38A169", ""),
        ("Iso Rigid\nO(d)×ℝ_+\n(R²=0.45)", fq_arm["zeroshot_iso_proc"]["post_shock_rmse"], fq_arm["zeroshot_iso_proc"]["crash_rate"], "#805AD5", "2.2× aniso"),
        ("Spec-Match\nHaar Q_rand\n(R²=0.00)", fq_arm["zeroshot_sw_rand_mean"]["post_shock_rmse"], fq_arm["zeroshot_sw_rand_mean"]["crash_rate"], "#E53E3E", "Null Q"),
        ("RowShuffle\n(Qwen2.5)", fq_arm["row_shuffle_sw_orth"]["post_shock_rmse"], fq_arm["row_shuffle_sw_orth"]["crash_rate"], "#A0AEC0", "Kill-Switch"),
    ]
    xc = np.arange(len(c_bars))
    bars_c = axC.bar(xc, [r[1] for r in c_bars], width=0.64, color=[r[3] for r in c_bars], edgecolor="white")
    for idx, (bar, r) in enumerate(zip(bars_c, c_bars)):
        lbl_v = f"{r[1]:.2f}\n({r[2]*100:.0f}%)"
        axC.text(bar.get_x() + bar.get_width() / 2.0, r[1] + 0.035, lbl_v, ha="center", va="bottom",
                 fontsize=6.8, fontweight="bold" if idx in (1, 2, 3) else "normal",
                 color=r[3] if idx in (1, 2, 3) else "#2D3748",
                 bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.88))

    axC.axhline(1.6508, color="#718096", linestyle="--", linewidth=0.95, label="NominalPD (1.65 m)")
    # Clean callout box with Salesforce ProGen2-medium native & zero-shot quad2d flight highlight
    pg_box = (
        f"32-AA ProGen2-med Quad2D Flight (0% MLPs):\n"
        f"• Native 0%-MLP: {fp_med['native_target']['post_shock_rmse']:.4f} m (0% cr — beats FF-RLS 0.0513!)\n"
        f"• Zero-Shot FeynV2→PG2 IsoProc: {fp_med['zeroshot_iso_proc']['post_shock_rmse']:.3f} m (0% cr vs Rand 2.32)"
    )
    axC.text(0.02, 0.97, pg_box, transform=axC.transAxes, ha="left", va="top", fontsize=6.7, fontweight="bold",
             color="#1A202C", bbox=dict(boxstyle="round,pad=0.28", facecolor="#EDF2F7", edgecolor="#CBD5E0"))

    axC.set_xticks(xc)
    axC.set_xticklabels([r[0] for r in c_bars], fontsize=6.8)
    axC.set_ylabel("Arm2Link Post-Shock RMSE (m, 64 eps)")
    axC.set_ylim(0, 2.48)
    axC.grid(axis="y", linestyle=":", alpha=0.45)
    axC.set_title("C. Exact Gauge Group: FeynV2 (0-SGD) → Qwen2.5-7B", pad=36)
    axC.legend(loc="lower right", bbox_to_anchor=(0.99, 0.99), fontsize=7.1, frameon=True, facecolor="white")

    fig.suptitle(
        "Phase IX (Exp 17L): Third-Party Biological Protein LLMs Obey the Shift-Equivariance Law & Universal Gauge-Group Dissection",
        fontsize=11.5, fontweight="bold", y=0.975,
    )
    fig.text(
        0.5, 0.025,
        "Zero shared training code, zero English tokens in ProGen2-small/medium (32-AA vocab), zero target robotics episodes in Panel C. "
        "Zero-Shear O(r)×D_+ enforces ||Q*ᵀQ* − I_r||_F = 3.3×10⁻¹⁴ (zero shear); 56% of the O(d)×ℝ_+ → GL(d) gap is pure diagonal spectral anisotropy.",
        ha="center", fontsize=8.0, color="#4A5568", style="italic",
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
