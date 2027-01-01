"""Generate Publication Figure 22 (Phase XVII — Exp 17U):
GPT-2-Small (126M-Param, 16L d=768, V=16,384, 300M Tokens) Scaling-Horizon &
Late-Training Entanglement Law + Cross-Universe Outer-Identity-Shell Falsification
(English BPE V=16,384 vs. UniRef50 Single-AA Proteins V=32 vs. Pure Symbolic Integers V=4096).

Three publication panels:
  A. GPT-2-Small (126M, 300M tokens) Scaling Trajectory: Bare 0%-MLP C1a MSE & LM PPL
     from 25M -> 300M tokens (testing Exp 16B late-training entanglement suppression).
  B. GPT-2-Small (16L, 300M tokens) Depth Inversion & Full (16L) vs. Half-Depth (8L)
     Closed-Loop Shock Robotics.
  C. 3-Universe Outer-Identity-Shell Falsification: Early-MLP Reliance (Delta-Loss when
     zeroing L0..L2 MLPs) & L2-ROM Evacuation Factor across English V=16,384, UniRef50
     Single-AA Proteins V=32, and Symbolic Integers V=4096.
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
    p17u = json.loads(
        (repo / "studies/borrowed_geometry/results/exp17u_scaling_and_universes/summary.json").read_text()
    )
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig22_exp17u_scaling_and_universes.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    regs = p17u["regimes"]
    arm_meta = [
        ("rope_baseline", "RoPE Baseline", "#2B6CB0", "o"),
        ("rope_compact_L2", "RoPE + Compact L2 ROM", "#0D9488", "D"),
        ("alibi_compact_L2", "ALiBi + Compact L2 ROM", "#047857", "*"),
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.9,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(18.6, 6.0), dpi=300)
    axA = fig.add_axes([0.055, 0.145, 0.275, 0.690])
    axB = fig.add_axes([0.390, 0.145, 0.265, 0.690])
    axC = fig.add_axes([0.715, 0.145, 0.265, 0.690])

    # =====================================================================
    # Panel A: GPT-2-Small (126M, V=16,384) 25M -> 300M Scaling Trajectory
    # =====================================================================
    if "gpt125m_english" in regs:
        g_arms = regs["gpt125m_english"]["arms"]
        axA_r = axA.twinx()
        axA_r.spines["top"].set_visible(False)
        for akey, lbl, col, mk in arm_meta:
            if akey not in g_arms:
                continue
            traj = g_arms[akey]["trajectory"]
            xs = [t["tokens_m"] for t in traj]
            c1a = [t["c1a_l64"]["mean"] for t in traj]
            ppls = [t["intact_ppl"]["mean"] for t in traj]
            ms = 9.0 if akey == "alibi_compact_L2" else 6.0
            axA.plot(xs, c1a, f"-{mk}", color=col, linewidth=2.0, markersize=ms, label=f"{lbl} (0%-MLP C1a)")
            axA_r.plot(xs, ppls, f"--{mk}", color=col, linewidth=1.2, markersize=ms * 0.65, alpha=0.55)
        axA.set_xlabel("Training Tokens (M)  [GPT-2-Small 16L d=768, V=16,384]")
        axA.set_ylabel("Bare 0%-MLP C1a MSE  [↓ Solid, Alive]")
        axA_r.set_ylabel("Intact Validation PPL  [↓ Dashed]", color="#4A5568")
        axA_r.tick_params(axis="y", colors="#4A5568", labelsize=7.0)
        axA.set_ylim(0.08, 1.05)
        axA.grid(True, linestyle=":", alpha=0.45)
        axA.legend(loc="upper right", fontsize=5.8, frameon=True, facecolor="white", framealpha=0.95)
    axA.set_title("A. 126M Scaling Trajectory (25M → 300M Tokens)", pad=10)

    # =====================================================================
    # Panel B: GPT-2-Small 16L Depth Slices (C1a) + 8L/16L Shock Robotics
    # =====================================================================
    if "gpt125m_english" in regs:
        g_arms = regs["gpt125m_english"]["arms"]
        present_g = [m for m in arm_meta if m[0] in g_arms]
        slices = [
            ("early_L0_L3", "Early\nL0..L3"),
            ("first_half", "1st Half\nL0..L7"),
            ("second_half", "2nd Half\nL8..L15"),
            ("full", "Full\nL0..L15"),
        ]
        x_s = np.arange(len(slices))
        w = 0.25
        for idx, (akey, lbl, col, _) in enumerate(present_g):
            dp = g_arms[akey]["depth_profile_final"]
            vals = [dp[sk]["c1a_l64"]["mean"] for sk, _ in slices]
            off = (idx - (len(present_g) - 1) / 2.0) * (w + 0.02)
            bars = axB.bar(x_s + off, vals, width=w, color=col, edgecolor="white", label=lbl)
            for b, v in zip(bars, vals):
                axB.text(b.get_x() + b.get_width() / 2.0, min(v + 0.02, 1.06), f"{v:.2f}",
                         ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=col)
        axB.set_xticks(x_s)
        axB.set_xticklabels([s[1] for s in slices], fontsize=7.0, fontweight="bold")
        axB.set_ylabel("Bare 0%-MLP C1a MSE @ 300M  [↓ Alive]")
        axB.set_ylim(0.0, 1.15)
        axB.grid(True, axis="y", linestyle=":", alpha=0.45)
        axB.legend(loc="upper right", fontsize=5.8, frameon=True, facecolor="white", framealpha=0.95)
    axB.set_title("B. 126M 16-Layer Depth Profile (Bare 0%-MLP)", pad=10)

    # =====================================================================
    # Panel C: 3-Universe Outer-Identity-Shell Falsification (Early-MLP dL)
    # =====================================================================
    univ_meta = [
        ("gpt125m_english", "English BPE\n(V=16,384, 300M)"),
        ("proteins_aa32", "UniRef50 Proteins\n(V=32 Single-AA)"),
        ("integers_v4096", "Symbolic Integers\n(V=4,096 Zero-Lex)"),
    ]
    present_u = [u for u in univ_meta if u[0] in regs]
    x_u = np.arange(len(present_u))
    w_u = 0.25
    for idx, (akey, lbl, col, _) in enumerate(arm_meta):
        vals = []
        for uk, _ in present_u:
            if akey in regs[uk]["arms"]:
                vals.append(regs[uk]["arms"][akey]["trajectory"][-1]["early_mlp_loss_delta"]["mean"])
            else:
                vals.append(0.0)
        off = (idx - 1.0) * (w_u + 0.02)
        bars = axC.bar(x_u + off, vals, width=w_u, color=col, edgecolor="white", label=lbl)
        for b, v in zip(bars, vals):
            if v > 0:
                axC.text(b.get_x() + b.get_width() / 2.0, v + 0.08, f"+{v:.2f}",
                         ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=col)
    axC.set_xticks(x_u)
    axC.set_xticklabels([u[1] for u in present_u], fontsize=6.8, fontweight="bold")
    axC.set_ylabel("Early-MLP Reliance ΔLoss (−L0..L2 MLPs)  [↓ Evacuated]")
    ymax_c = max(
        [
            regs[uk]["arms"][ak]["trajectory"][-1]["early_mlp_loss_delta"]["mean"]
            for uk, _ in present_u
            for ak in regs[uk]["arms"]
        ] + [1.0]
    )
    axC.set_ylim(0.0, ymax_c * 1.24)
    axC.grid(True, axis="y", linestyle=":", alpha=0.45)
    axC.legend(loc="upper right", fontsize=5.8, frameon=True, facecolor="white", framealpha=0.95)
    axC.set_title("C. 3-Universe Outer-Identity-Shell Falsification", pad=10)

    fig.suptitle(
        "Phase XVII (Exp 17U): GPT-2-Small (126M, V=16,384, 300M Tok) Scaling Law & 3-Universe Outer-Identity-Shell Falsification",
        fontsize=9.8, fontweight="bold", y=0.975,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Publication Figure 22 -> {out_path}")


if __name__ == "__main__":
    main()
