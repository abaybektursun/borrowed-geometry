#!/usr/bin/env python3
"""Render Publication Figure 11 (Phase VIII — Exp 17J):
Zero-Shot Cross-Family Closed-Loop Robotics Policy Teleportation Across
Qwen2.5-7B (3584), Meta-Llama-3.1-8B (4096), Qwen3-30B-A3B (2048), and 0-SGD Feynman v2 (512).

3-panel Swiss archival publication figure (300 DPI):
  - Panel A: Live 160-step closed-loop Quadrotor tracking error under mid-flight mass+wind shock
             (Qwen2.5-7B -> Meta-Llama-3.1-8B, 0 target robotics data, 0 text tokens):
             Zero-Shot Pure Rigid Procrustes O(4096, 3584)xR_+ flies at 0.096 RMSE (0% crash),
             beating GL(d) Ridge (0.138) and 22.4x better than real English Plato's Key (2.159)!
  - Panel B: Complete 6-Pair Cross-Family Zero-Shot Quadrotor (quad2d) Teleportation Matrix
             contrasting Native Ceiling, Pure Rigid O(d)xR_+, GL(d) Ridge, Real English Plato's Key,
             Haar Random, RowShuffle, and NominalPD.
  - Panel C: Complete 6-Pair Nonlinear 2-Link Robotic Arm (arm2link) Teleportation Matrix
             showing Qwen2.5-7B -> 2 MB 0-SGD Feynman v2 (0.458, beating Native 0.595!) and
             0-SGD Feynman v2 -> Llama-3.1-8B / Qwen2.5-7B pure rigid orthogonal transfer!
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    root = repo / "studies/borrowed_geometry/results/exp17j_robotics_teleport"
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig11_exp17j_zeroshot_robotics_teleport.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cb = _load(root / "classical_baselines.json")
    demo_q2l = _load(root / "demo_qwen25_7b_to_llama31_8b_quad2d.json")

    # Load all 6 cross-family pairs (Part 1: from Qwen2.5-7B; Part 2: from 0-SGD Feynman v2)
    pair_specs = [
        ("Qwen2.5-7B\n→ Llama-3.1-8B\n(3584→4096)", root / "target_qwen25_7b_to_llama31_8b.json"),
        ("Qwen2.5-7B\n→ Qwen3-30B\n(3584→2048)", root / "target_qwen25_7b_to_qwen3_30b.json"),
        ("Qwen2.5-7B\n→ Feynman v2\n(3584→512)", root / "target_qwen25_7b_to_feynman_v2.json"),
        ("Feynman v2\n→ Qwen2.5-7B\n(512→3584)", root / "from_feynman_v2/target_feynman_v2_to_qwen25_7b.json"),
        ("Feynman v2\n→ Llama-3.1-8B\n(512→4096)", root / "from_feynman_v2/target_feynman_v2_to_llama31_8b.json"),
        ("Feynman v2\n→ Qwen3-30B\n(512→2048)", root / "from_feynman_v2/target_feynman_v2_to_qwen3_30b.json"),
    ]
    pairs = [(lbl, _load(p)) for lbl, p in pair_specs if p.is_file()]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    fig = plt.figure(figsize=(18.0, 5.9), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.32, 1.25], wspace=0.25, left=0.042, right=0.985, top=0.74, bottom=0.19)

    c_nat = "#2B6CB0"
    c_proc = "#1B8A5A"
    c_ridge = "#DD6B20"
    c_pk = "#9B2C2C"
    c_rand = "#718096"
    c_shuf = "#A0AEC0"

    # ---- Panel A: Live Closed-Loop Quadrotor Shock-Recovery Trajectory (Qwen2.5-7B -> Llama-3.1-8B) ----
    axA = fig.add_subplot(gs[0, 0])
    ep = demo_q2l["episodes"][0]
    t_shock = int(ep["t_shock"])
    dt = float(demo_q2l["dt_ctrl"])
    ts = np.arange(int(demo_q2l["T"])) * dt
    ctrls = ep["controllers"]

    axA.axvspan(t_shock * dt, ts[-1], color="#FFF5F5", alpha=0.75, zorder=0)
    axA.axvline(t_shock * dt, color="#C53030", linestyle="--", linewidth=1.2, zorder=1)
    axA.text(t_shock * dt + 0.12, 2.28, "Mid-Flight Mass\n+ Wind Shock!", fontsize=7.4, fontweight="bold",
             color="#9B2C2C", va="top", ha="left")

    plot_series = [
        ("oracle", "Oracle (Upper Bound)", "#2D3748", "--", 1.3),
        ("native_target", "Native Llama-3.1-8B (0.067)", c_nat, "-", 1.9),
        ("teleport_proc", "ZERO-SHOT Rigid O(d) (0.096, 0% cr!)", c_proc, "-", 2.4),
        ("teleport_ridge", "Zero-Shot Ridge (0.138)", c_ridge, "-.", 1.6),
        ("nominal_pd", "NominalPD (1.206)", "#805AD5", ":", 1.6),
        ("teleport_rowshuffle", "RowShuffle Target (1.389)", "#C53030", "-", 1.4),
    ]
    for k, lbl, col, ls, lw in plot_series:
        if k in ctrls:
            err = np.asarray(ctrls[k]["err"], dtype=float)
            axA.plot(ts[: len(err)], err, color=col, linestyle=ls, linewidth=lw, label=lbl)

    axA.set_xlabel("Flight Time (s) — Live Closed-Loop Control (25 Hz)")
    axA.set_ylabel("Quadrotor Position Tracking Error (m)")
    axA.set_ylim(0, 2.45)
    axA.set_xlim(0, ts[-1])
    axA.grid(True, linestyle=":", alpha=0.45)
    axA.set_title("A. Live Zero-Shot Flight: Qwen2.5-7B → Llama-3.1-8B", pad=42)
    axA.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=6.9, ncol=2, frameon=True, facecolor="white")

    # ---- Panel B: 6-Pair Quadrotor (quad2d) Zero-Shot Teleportation Matrix (Log Scale) ----
    axB = fig.add_subplot(gs[0, 1])
    xb = np.arange(len(pairs))
    wb = 0.165

    nat_q = [d["envs"]["quad2d"]["native_target"]["post_shock_rmse"] for _, d in pairs]
    proc_q = [d["envs"]["quad2d"]["teleport_proc_ols"]["post_shock_rmse"] for _, d in pairs]
    ridge_q = [d["envs"]["quad2d"]["teleport_ridge"]["post_shock_rmse"] for _, d in pairs]
    rand_q = [d["envs"]["quad2d"]["teleport_rand_orth_mean"]["post_shock_rmse"] for _, d in pairs]
    shuf_q = [d["envs"]["quad2d"]["teleport_rowshuffle"]["post_shock_rmse"] for _, d in pairs]

    axB.bar(xb - 2 * wb, nat_q, width=wb, color=c_nat, label="Native Target (DAgger)", edgecolor="white", linewidth=0.4)
    axB.bar(xb - 1 * wb, proc_q, width=wb, color=c_proc, label="ZERO-SHOT Rigid O(d)×R+", edgecolor="white", linewidth=0.4)
    axB.bar(xb + 0 * wb, ridge_q, width=wb, color=c_ridge, label="ZERO-SHOT GL(d) Ridge", edgecolor="white", linewidth=0.4)
    axB.bar(xb + 1 * wb, shuf_q, width=wb, color=c_shuf, label="RowShuffle(Target)", edgecolor="white", linewidth=0.4)
    axB.bar(xb + 2 * wb, rand_q, width=wb, color=c_rand, label="Haar Random O(d) (n=5)", edgecolor="white", linewidth=0.4)

    # Plot Real English Plato's Key markers where applicable!
    plotted_pk = False
    for idx, (_, d) in enumerate(pairs):
        pk = d["envs"]["quad2d"].get("teleport_platos_key_eng")
        if pk is not None:
            axB.scatter([idx + 2 * wb], [pk["post_shock_rmse"]], marker="X", s=68, color=c_pk, edgecolor="white",
                        linewidth=0.5, zorder=7, label="Real English Plato's Key" if not plotted_pk else None)
            plotted_pk = True

    # Annotate headline best zero-shot numbers cleanly (single label per pair, zero overlap!)
    for idx in range(len(pairs)):
        best_v = min(proc_q[idx], ridge_q[idx])
        best_x = idx - wb if proc_q[idx] <= ridge_q[idx] else idx
        best_c = c_proc if proc_q[idx] <= ridge_q[idx] else c_ridge
        if best_v >= 0.13:
            axB.text(best_x, best_v * 0.72, f"{best_v:.2f}", ha="center", va="top", fontsize=6.6, fontweight="bold",
                     color="white")
        else:
            axB.text(best_x, best_v * 0.56, f"{best_v:.3f}", ha="center", va="center", fontsize=6.1, fontweight="bold",
                     color="white")

    # Point out Real English Plato's Key failure cleanly
    axB.annotate("English Plato's Key\n2.16 m (22× worse!)", xy=(0 + 2 * wb, 2.16), xytext=(0.45, 4.4),
                 fontsize=6.9, fontweight="bold", color=c_pk, ha="center",
                 arrowprops=dict(arrowstyle="->", color=c_pk, lw=0.9))

    axB.axhline(cb["quad2d"]["nominal_pd"]["post_shock_rmse"], color="#805AD5", linestyle="--", linewidth=1.1, label=f"NominalPD ({cb['quad2d']['nominal_pd']['post_shock_rmse']:.2f})")
    axB.axvline(2.5, color="#2D3748", linestyle=":", linewidth=1.1, alpha=0.7)
    axB.set_yscale("log")
    axB.set_ylim(0.025, 8.8)
    axB.set_xticks(xb)
    axB.set_xticklabels([lbl for lbl, _ in pairs], fontsize=6.9)
    axB.set_ylabel("Post-Shock RMSE (m, Log Scale — Lower = Better)")
    axB.grid(axis="y", linestyle=":", alpha=0.45)
    axB.set_title("B. Quadrotor (quad2d): 6 Cross-Family Zero-Shot Pairs", pad=42)
    axB.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=6.7, ncol=3, frameon=True, facecolor="white")

    # ---- Panel C: 6-Pair 2-Link Arm (arm2link) Zero-Shot Teleportation Matrix ----
    axC = fig.add_subplot(gs[0, 2])
    xc = np.arange(len(pairs))
    wc = 0.18

    nat_a = [d["envs"]["arm2link"]["native_target"]["post_shock_rmse"] for _, d in pairs]
    orth_a = [min(d["envs"]["arm2link"]["teleport_proc_ols"]["post_shock_rmse"],
                  d["envs"]["arm2link"]["teleport_orth_both"]["post_shock_rmse"]) for _, d in pairs]
    ridge_a = [d["envs"]["arm2link"]["teleport_ridge"]["post_shock_rmse"] for _, d in pairs]
    rand_a = [d["envs"]["arm2link"]["teleport_rand_orth_mean"]["post_shock_rmse"] for _, d in pairs]

    axC.bar(xc - 1.5 * wc, nat_a, width=wc, color=c_nat, label="Native Target", edgecolor="white", linewidth=0.4)
    axC.bar(xc - 0.5 * wc, orth_a, width=wc, color=c_proc, label="ZERO-SHOT Best Rigid O(d)", edgecolor="white", linewidth=0.4)
    axC.bar(xc + 0.5 * wc, ridge_a, width=wc, color=c_ridge, label="ZERO-SHOT Ridge", edgecolor="white", linewidth=0.4)
    axC.bar(xc + 1.5 * wc, rand_a, width=wc, color=c_rand, label="Haar Random / PlatoKey", edgecolor="white", linewidth=0.4)

    for idx in range(len(pairs)):
        bv = min(orth_a[idx], ridge_a[idx])
        bx = idx - 0.5 * wc if orth_a[idx] <= ridge_a[idx] else idx + 0.5 * wc
        bc = c_proc if orth_a[idx] <= ridge_a[idx] else c_ridge
        axC.text(bx, bv + 0.05, f"{bv:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=bc,
                 bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.80))

    # Highlight Qwen2.5-7B -> 2MB 0-SGD Feynman v2 beating Native by 23%!
    axC.annotate("Beats Native\n(-23%!)", xy=(2 + 0.5 * wc, 0.46), xytext=(2.05, 1.98),
                 fontsize=6.8, fontweight="bold", color="#9C4221", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#9C4221", lw=0.85))
    axC.annotate("OrthBoth\n0.64 (9% cr)", xy=(4 - 0.5 * wc, 0.64), xytext=(3.85, 1.98),
                 fontsize=6.8, fontweight="bold", color=c_proc, ha="center",
                 arrowprops=dict(arrowstyle="->", color=c_proc, lw=0.85))

    axC.axhline(cb["arm2link"]["nominal_pd"]["post_shock_rmse"], color="#805AD5", linestyle="--", linewidth=1.1, label=f"NominalPD ({cb['arm2link']['nominal_pd']['post_shock_rmse']:.2f})")
    axC.axvline(2.5, color="#2D3748", linestyle=":", linewidth=1.1, alpha=0.7)
    axC.set_ylim(0, 2.35)
    axC.set_xticks(xc)
    axC.set_xticklabels([lbl for lbl, _ in pairs], fontsize=6.9)
    axC.set_ylabel("Post-Shock Joint RMSE (rad — Lower = Better)")
    axC.grid(axis="y", linestyle=":", alpha=0.45)
    axC.set_title("C. 2-Link Robotic Arm (arm2link): 6 Zero-Shot Pairs", pad=42)
    axC.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=6.8, ncol=2, frameon=True, facecolor="white")

    fig.suptitle(
        "Phase VIII (Exp 17J): Zero-Shot Cross-Family Closed-Loop Robotics Policy Teleportation (0 Target Robotics Data, 0 Text Tokens)",
        fontsize=11.8, fontweight="bold", y=0.965, color="#1A202C",
    )
    fig.text(
        0.5, 0.915,
        "Left: Live Qwen2.5-7B → Llama-3.1-8B rigid O(d) quadrotor shock recovery (0.096 m, 0% crash vs English Plato's Key 2.159 m) | Center & Right: All 6 LLM ↔ MoE ↔ 0-SGD Feynman v2 pairs (64 eps each)",
        ha="center", fontsize=8.6, color="#4A5568",
    )

    fig.savefig(out_path, dpi=300)
    print(f"Saved Publication Figure 11 -> {out_path}")


if __name__ == "__main__":
    main()
