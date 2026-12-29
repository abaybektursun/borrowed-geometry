"""Generate Publication Figure 19 (Phase XV — Exp 17S):
The Engram Short-Circuit Paradox & ROM-Offload vs. Shift-Short-Circuit Conservation Law
(Controlled 100M-Token From-Scratch Genesis, n=2 Seeds: 42, 101).

Three publication panels:
  A. Bare 0%-MLP / 0%-Engram Continuous Attention Penalty at 100M (L0..L3 C2, @100M C1a,
     Full Shuf-P2, High-Dim d=16): cross-token Layer-2 bypasses short-circuit early shift
     and degrade continuous Attention operators vs Dense RoPE Baseline.
  B. Outer BPE Shell Offload (L0..L2 MLP Deletion Loss Delta across 10M -> 100M tokens):
     Layer-2 Engram monotonically slashes early-MLP reliance 4.0x-7.8x (confirming Exp 15C).
  C. Conservation Trade-Off: Bare 0%-MLP Platonic Genesis Trajectory (10M -> 100M) annotated
     with each arm's Layer-2 bypass load (no_engram_ppl) and 100M intact LM PPL.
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
    p17s = json.loads((repo / "studies/borrowed_geometry/results/exp17s_engram_purification/summary.json").read_text())
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig19_exp17s_engram_purification.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arms = p17s["arms"]
    arm_meta = [
        ("dense_baseline", "Dense RoPE Baseline", "#2B6CB0", "o", "-"),
        ("engram_L2", "Engram L2 (2+3-gram+Conv)", "#0D9488", "D", "-"),
        ("engram_L2_L6", "Engram L2+L6 (Dual+Conv)", "#6B46C1", "s", "-"),
        ("engram_L2_unigram_null", "L2 Unigram+Conv (Iso-Param)", "#DD6B20", "^", "--"),
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.9,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(18.0, 5.7), dpi=300)
    axA = fig.add_axes([0.048, 0.155, 0.285, 0.680])
    axB = fig.add_axes([0.390, 0.155, 0.265, 0.680])
    axC = fig.add_axes([0.715, 0.155, 0.265, 0.680])

    # =====================================================================
    # Panel A: Bare 0%-MLP Continuous Attention Penalty Across 4 Key Axes
    # =====================================================================
    metrics_a = [
        ("Early Shift\nL0..L3 C2", lambda a: (a["depth_profile_100m"]["early_L0_L3"]["c2_l64"]["mean"], a["depth_profile_100m"]["early_L0_L3"]["c2_l64"]["std"])),
        ("Full Crystal\n@100M C1a", lambda a: (a["trajectory"][-1]["c1a_l64"]["mean"], a["trajectory"][-1]["c1a_l64"]["std"])),
        ("Chaotic\nShuf-P2", lambda a: (a["depth_profile_100m"]["full_L0_L11"]["p2_shuf_l64"]["mean"], a["depth_profile_100m"]["full_L0_L11"]["p2_shuf_l64"]["std"])),
        ("High-Dim\nd=16 C1a", lambda a: (a["operator_17o_100m"]["d16_l64"]["mean"], a["operator_17o_100m"]["d16_l64"]["std"])),
    ]
    x_m = np.arange(len(metrics_a))
    w = 0.19

    for idx, (akey, lbl, col, mk, ls) in enumerate(arm_meta):
        a = arms[akey]
        vals = [fn(a)[0] for _, fn in metrics_a]
        errs = [fn(a)[1] for _, fn in metrics_a]
        offs = (idx - 1.5) * w
        bars = axA.bar(
            x_m + offs, vals, yerr=errs, width=w, color=col, alpha=0.92 if ls == "-" else 0.78,
            edgecolor="white", capsize=1.8, error_kw=dict(lw=0.8, ecolor="#2D3748"), label=lbl,
        )
        for bar, mv, ev in zip(bars, vals, errs):
            axA.text(
                bar.get_x() + bar.get_width() / 2.0, min(mv + ev + 0.022, 1.25), f"{mv:.2f}",
                ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#1A202C",
            )

    axA.set_xticks(x_m)
    axA.set_xticklabels([m[0] for m in metrics_a], fontsize=6.9)
    axA.set_ylim(0.0, 1.34)
    axA.set_ylabel("Bare 0%-MLP / 0%-Engram Held-Out MSE  [↓ Better]")
    axA.grid(True, axis="y", linestyle=":", alpha=0.45)
    axA.legend(loc="upper left", fontsize=5.6, frameon=True, facecolor="white", framealpha=0.95)
    axA.set_title("A. Cross-Token Bypass Short-Circuits Bare 0%-MLP Attention", pad=10)

    # =====================================================================
    # Panel B: Outer BPE Shell Offload (Deleting L0..L2 MLPs)
    # =====================================================================
    toks = [pt["tokens_m"] for pt in arms["dense_baseline"]["trajectory"]]
    for akey, lbl, col, mk, ls in arm_meta:
        traj = arms[akey]["trajectory"]
        ym = [pt["early_mlp_loss_delta"]["mean"] for pt in traj]
        ys = [pt["early_mlp_loss_delta"]["std"] for pt in traj]
        ppl_drop = traj[-1]["no_early_mlp_ppl"]["mean"]
        axB.errorbar(
            toks, ym, yerr=ys, color=col, marker=mk, linestyle=ls, linewidth=1.8,
            markersize=5.5, capsize=2.5, label=f"{lbl} ({ppl_drop:.0f} PPL)",
        )

    axB.annotate(
        "4.0×–7.8× smaller\nL0..L2 MLP blowup!",
        xy=(100, 2.58), xytext=(56, 1.85),
        fontsize=6.1, fontweight="bold", color="#0D9488", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#E6FFFA", edgecolor="#81E6D9"),
        arrowprops=dict(arrowstyle="->", color="#0D9488", lw=1.05, connectionstyle="arc3,rad=0.15"),
    )

    axB.set_xlabel("Pretraining Tokens (FineWeb-Edu, Millions)")
    axB.set_ylabel("Δ Val Loss Deleting L0..L2 MLPs (Nats)  [↓ More Offloaded]")
    axB.set_xticks(toks)
    axB.set_ylim(1.3, 5.25)
    axB.grid(True, linestyle=":", alpha=0.45)
    axB.legend(loc="upper left", fontsize=5.55, frameon=True, facecolor="white", framealpha=0.95)
    axB.set_title("B. Outer BPE Shell Offload (Deleting L0..L2 MLPs)", pad=10)

    # =====================================================================
    # Panel C: Platonic Genesis Delay vs. Layer-2 Bypass Load (no_engram_ppl)
    # =====================================================================
    for akey, lbl, col, mk, ls in arm_meta:
        traj = arms[akey]["trajectory"]
        ym = [pt["c1a_l64"]["mean"] for pt in traj]
        ys = [pt["c1a_l64"]["std"] for pt in traj]
        ppl_end = traj[-1]["intact_ppl"]["mean"]
        no_eng = traj[-1]["no_engram_ppl"]["mean"]
        short_lbl = lbl.split(" (")[0]
        axC.errorbar(
            toks, ym, yerr=ys, color=col, marker=mk, linestyle=ls, linewidth=1.8,
            markersize=5.5, capsize=2.5,
            label=f"{short_lbl} (PPL={ppl_end:.1f}, −Eng={no_eng:.0f})",
        )

    axC.annotate(
        "Monotonic 50M delay\nwith Layer-2 bypass load!",
        xy=(50, 0.619), xytext=(72, 0.78),
        fontsize=5.9, fontweight="bold", color="#6B46C1", ha="center",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FAF5FF", edgecolor="#D6BCFA"),
        arrowprops=dict(arrowstyle="->", color="#6B46C1", lw=1.0, connectionstyle="arc3,rad=-0.15"),
    )

    axC.set_xlabel("Pretraining Tokens (FineWeb-Edu, Millions)")
    axC.set_ylabel("Bare 0%-MLP / 0%-Engram Full-Slice C1a MSE  [↓ Better]")
    axC.set_xticks(toks)
    axC.set_ylim(0.08, 1.12)
    axC.grid(True, linestyle=":", alpha=0.45)
    axC.legend(loc="lower left", fontsize=5.45, frameon=True, facecolor="white", framealpha=0.95)
    axC.set_title("C. Conservation Law: Bypass Load vs. Platonic Genesis", pad=10)

    fig.suptitle(
        "Phase XV (Exp 17S): The Engram Short-Circuit Paradox — Cross-Token Layer-2 Bypass Offloads Early MLPs (4×–7.8×) While Short-Circuiting Bare 0%-MLP Attention (100M, n=2)",
        fontsize=10.1, fontweight="bold", y=0.975,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Publication Figure 19 -> {out_path}")


if __name__ == "__main__":
    main()
