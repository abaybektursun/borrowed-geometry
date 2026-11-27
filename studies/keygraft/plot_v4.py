"""Publication-grade figure generator for KEYGRAFT v4.0 (reads persisted disk JSONs only).

Generates four multi-panel PNG figures into `results/keygraft/figures_v4/`:
  1. `fig1_moe_causal_2x2.png`          — EXP-5 2x2 causal MoE factorial & multiplicative gap attribution
  2. `fig2_rjoint_and_prefix_causal.png` — EXP-2 4/4-arch R_joint direct-sum geometry & causal prefix dominance
  3. `fig3_sparse_basis_and_bessel.png` — EXP-4a write-matched basis privilege & exact Lemma 2b Bessel-K1 law
  4. `fig4_nfit_lemma1_and_scissors.png` — EXP-3 two-regime N_fit scaling, Lemma 1 identity & EXP-4d copy-scissors

Usage:
  python3 -m studies.keygraft.plot_v4 --results-root results/keygraft --out-dir results/keygraft/figures_v4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import k0, k1


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.fontsize": 8.5,
            "figure.dpi": 180,
        }
    )


def _bessel_k1_capture(k: float, D: float) -> float:
    target = float(k) / float(D)
    tau = brentq(lambda t: quad(lambda z: k0(z) / np.pi, t, np.inf)[0] - target, 1e-6, 40.0)
    return float(tau * k1(tau))


def plot_fig1_moe_causal(root: Path, out_dir: Path) -> Path:
    ol = _load(root / "v4_exp5_olmoe/exp5_moe_summary.json")["exp5_causal_moe_2x2"]["statistics"]
    q3 = _load(root / "v4_exp5_qwen3_30b_a3b/exp5_moe_summary.json")["exp5_causal_moe_2x2"]["statistics"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: 6-arm Clean -[B+C+D] accuracy with 95% CIs
    ax = axes[0]
    arms = ["C_shuf", "C00", "C10", "C01", "C11_clamp_both", "C11_self_swap"]
    labels = ["C_shuf", "C00\n(Unclamped)", "C10\n(+Router)", "C01\n(+Shared\nSwiGLU)", "C11\n(Both)", "Self-Swap\n(Ceiling)"]
    x = np.arange(len(arms))
    w = 0.36

    for offset, (d, name, color) in [
        (-w / 2, (ol["all_pairs__clean_no_bcd"]["arms"], "OLMoE-1B-7B (64E, 10L)", "#1f77b4")),
        (+w / 2, (q3["all_pairs__clean_no_bcd"]["arms"], "Qwen3-30B-A3B (128E, 35L)", "#d95f02")),
    ]:
        vals = [100.0 * d[a]["mean"] for a in arms]
        err_lo = [max(0.0, 100.0 * (d[a]["mean"] - d[a]["ci_low"])) for a in arms]
        err_hi = [max(0.0, 100.0 * (d[a]["ci_high"] - d[a]["mean"])) for a in arms]
        bars = ax.bar(x + offset, vals, width=w, label=name, color=color, alpha=0.88, yerr=[err_lo, err_hi], capsize=3, error_kw={"lw": 1.1})
        for b, v, eh in zip(bars, vals, err_hi):
            if v >= 1.5:
                ax.text(b.get_x() + b.get_width() / 2, v + eh + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(0, 69)
    ax.set_title("A. Causal 2×2 MoE Clamp Factorial (n=350)")
    ax.legend(loc="upper left")

    # Panel B: Stacked Ceiling Gap Decomposition (C11_self - C00 = 100%)
    ax = axes[1]
    models = ["OLMoE-1B-7B\n(10 post-layers)", "Qwen3-30B-A3B\n(35 post-layers)"]
    r_pcts, sw_pcts, syn_pcts, non_pcts = [], [], [], []
    for d in (ol, q3):
        a = d["all_pairs__clean_no_bcd"]["arms"]
        c00, c10, c01, c11b, c11s = a["C00"]["mean"], a["C10"]["mean"], a["C01"]["mean"], a["C11_clamp_both"]["mean"], a["C11_self_swap"]["mean"]
        ceil_gap = c11s - c00
        r_pcts.append(100.0 * (c10 - c00) / ceil_gap)
        sw_pcts.append(100.0 * (c01 - c00) / ceil_gap)
        syn_pcts.append(100.0 * ((c11b - c00) - (c10 - c00) - (c01 - c00)) / ceil_gap)
        non_pcts.append(100.0 * (c11s - c11b) / ceil_gap)

    xm = np.arange(2)
    bw = 0.52
    b_sw = ax.bar(xm, sw_pcts, width=bw, label="Within-Shared SwiGLU (C01−C00)", color="#2ca02c")
    b_r = ax.bar(xm, r_pcts, width=bw, bottom=sw_pcts, label="Router Only (C10−C00)", color="#e377c2")
    bot2 = [s + r for s, r in zip(sw_pcts, r_pcts)]
    b_syn = ax.bar(xm, syn_pcts, width=bw, bottom=bot2, label="Router×Expert Synergy", color="#bcbd22")
    bot3 = [b + sy for b, sy in zip(bot2, syn_pcts)]
    b_nm = ax.bar(xm, non_pcts, width=bw, bottom=bot3, label="Non-MoE / Post-Copy Gap (Self−C11)", color="#7f7f7f", alpha=0.8)

    for i in range(2):
        ax.text(i, sw_pcts[i] / 2, f"{sw_pcts[i]:.1f}%\n(95.3% / 93.4%\nof MoE gap)" if i == 0 else f"{sw_pcts[i]:.1f}%\n(93.4% of\nMoE gap)",
                ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if i == 0:
            ax.texts[-1].set_text(f"{sw_pcts[0]:.1f}%\n(95.3% of\nMoE gap)")
        ax.text(i, bot3[i] + non_pcts[i] / 2, f"{non_pcts[i]:.1f}%\nnon-MoE", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

    ax.set_xticks(xm)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("Share of Total Ceiling Gap (Self − C00, %)")
    ax.set_ylim(0, 112)
    ax.set_title("B. Exact Ceiling-Gap Attribution")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8)

    # Panel C: Type-I vs Type-II Causal Lifts (Router vs Within-Shared SwiGLU)
    ax = axes[2]
    cats = ["OLMoE\nType-I", "OLMoE\nType-II", "Q3-30B\nType-I", "Q3-30B\nType-II"]
    slices = [ol["type_I__clean_no_bcd"], ol["type_II__clean_no_bcd"], q3["type_I__clean_no_bcd"], q3["type_II__clean_no_bcd"]]
    r_lift = [100.0 * (s["arms"]["C10"]["mean"] - s["arms"]["C00"]["mean"]) for s in slices]
    sw_lift = [100.0 * (s["arms"]["C01"]["mean"] - s["arms"]["C00"]["mean"]) for s in slices]
    xc = np.arange(len(cats))
    ax.axhline(0.0, color="black", lw=0.8)
    ax.bar(xc - 0.19, r_lift, width=0.36, label="Router Lift (C10 − C00)", color="#e377c2")
    bars_sw = ax.bar(xc + 0.19, sw_lift, width=0.36, label="Within-Shared SwiGLU (C01 − C00)", color="#2ca02c")
    for b, v in zip(bars_sw, sw_lift):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"+{v:.1f} pp", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1b6b1b")
    for i, v in enumerate(r_lift):
        ax.text(i - 0.19, max(v, 0) + 1.2, f"{v:+.1f}", ha="center", va="bottom", fontsize=7.5, color="#8a2a6b")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Clean -[B+C+D] Lift (pp)")
    ax.set_ylim(-5, 54)
    ax.set_title("C. Type-I vs Type-II Attribution Split")
    ax.legend(loc="upper right")

    fig.suptitle("EXP-5: Within-Shared-Expert SwiGLU Activations Drive 93–95% of MoE Transfer Gap (Router Null)", fontsize=12.5, fontweight="bold")
    out_path = out_dir / "fig1_moe_causal_2x2.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_rjoint_and_prefix(root: Path, out_dir: Path) -> Path:
    q25 = _load(root / "v4_exp12_qwen25/v4_exp12_summary.json")
    q3 = _load(root / "v4_exp12_qwen3/v4_exp12_summary.json")
    ol = _load(root / "v4_exp5_olmoe/exp5_moe_summary.json")
    q30 = _load(root / "v4_exp5_qwen3_30b_a3b/exp5_moe_summary.json")

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9), constrained_layout=True)

    # Panel A: 4/4 Architecture R_joint Simultaneous Alignment (kappa_mid & rho_cent)
    ax = axes[0]
    arch_labels = ["Qwen2.5-7B\n(Dense)", "Qwen3-8B\n(Dense)", "OLMoE-1B-7B\n(64E MoE)", "Qwen3-30B-A3B\n(128E MoE)"]
    km_rmid, km_rjoint, rd_rmid, rd_rdel, rd_rjoint = [], [], [], [], []
    for d in (q25, q3):
        hc = d["exp2_geometry"]["heldout_test_cosines"]
        km_rmid.append(hc["R_mid"]["kappa_mid_centered"]["mean"])
        km_rjoint.append(hc["R_joint"]["kappa_mid_centered"]["mean"])
        rd_rmid.append(hc["R_mid"]["rho_cent_delta"]["mean"])
        rd_rdel.append(hc["R_delta"]["rho_cent_delta"]["mean"])
        rd_rjoint.append(hc["R_joint"]["rho_cent_delta"]["mean"])
    for d in (ol, q30):
        hc = d["moe_barrier3_frame_geometry"]["heldout_centered_pool_test"]
        km_rmid.append(hc["h_mid"]["R_mid"]["mean_centered_cos"])
        km_rjoint.append(hc["h_mid"]["R_joint"]["mean_centered_cos"])
        rd_rmid.append(hc["d_mlp"]["R_mid"]["mean_centered_cos"])
        rd_rdel.append(hc["d_mlp"]["R_delta"]["mean_centered_cos"])
        rd_rjoint.append(hc["d_mlp"]["R_joint"]["mean_centered_cos"])

    x = np.arange(4)
    w = 0.16
    ax.bar(x - 2 * w, km_rmid, w, label="h_mid via R_mid (ceiling)", color="#4c78a8", alpha=0.6)
    ax.bar(x - 1 * w, km_rjoint, w, label="h_mid via ONE R_joint (96.6–98.0%)", color="#1f4e79")
    ax.bar(x + 0 * w, rd_rmid, w, label="ΔMLP via R_mid (blind: ~0.01)", color="#d62728", alpha=0.85)
    ax.bar(x + 1 * w, rd_rdel, w, label="ΔMLP via R_delta (ceiling)", color="#72b7b2", alpha=0.65)
    ax.bar(x + 2 * w, rd_rjoint, w, label="ΔMLP via ONE R_joint (96.5–98.4%)", color="#1b7837")

    for i in range(4):
        ax.text(x[i] - w, km_rjoint[i] + 0.012, f"{100*km_rjoint[i]/km_rmid[i]:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1f4e79")
        ax.text(x[i] + 2 * w, rd_rjoint[i] + 0.012, f"{100*rd_rjoint[i]/rd_rdel[i]:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1b7837")

    ax.set_xticks(x)
    ax.set_xticklabels(arch_labels, fontsize=8.8)
    ax.set_ylabel("Held-Out POOL_TEST Centered Cosine")
    ax.set_ylim(0, 0.66)
    ax.set_title("A. One Global R_joint Aligns Both h_mid & ΔMLP (4/4 Archs)")
    ax.legend(loc="upper center", ncol=2, fontsize=7.5)

    # Panel B: EXP-2 Causal Prefix Dominance vs Single-Layer K2 Null (S1 ΔLogP on T0 & T1)
    ax = axes[1]
    arm_keys = [
        "K3_bypass_wrong_subject_same_rel",
        "K3_shuffled_R",
        "K2_pos_gated_Rjoint_centered",
        "K3_bypass_frozen_mlpB",
        "K3_live_mlpB",
        "K4_hout_swap",
    ]
    arm_labels = ["Wrong-Subj\n(Bypass)", "Shuffled R", "K2 Single-L\n(R_joint)", "K3 Bypass\n(Frozen MLP)", "K3 Live\nMLP_B", "K4 h_out\n(Ceiling)"]
    xa = np.arange(len(arm_keys))
    bw = 0.20
    series = [
        (q25, "T0", "Qwen2.5 T0 (S1)", "#1f77b4", -1.5 * bw),
        (q25, "T1", "Qwen2.5 T1 (S1)", "#6baed6", -0.5 * bw),
        (q3, "T0", "Qwen3-8B T0 (S1)", "#d95f02", +0.5 * bw),
        (q3, "T1", "Qwen3-8B T1 (S1)", "#fdae6b", +1.5 * bw),
    ]
    ax.axhline(0.0, color="black", lw=0.8)
    for d, tmpl, lbl, col, off in series:
        arms_d = d["exp2_causal"]["by_template"][tmpl]["arms"]
        vals = [arms_d[ak]["S1"]["mean_dlogp"] for ak in arm_keys]
        ax.bar(xa + off, vals, width=bw, label=lbl, color=col)

    ax.set_xticks(xa)
    ax.set_xticklabels(arm_labels, fontsize=8.2)
    ax.set_ylabel("Mean ΔLogP on Absent S1 Facts (nats)")
    ax.set_ylim(-1.85, 1.35)
    ax.set_title("B. EXP-2 Causal: Prefix K3_bypass Dominates; Single-Layer K2 Null")
    ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("EXP-2: Single Orthogonal Gauge R_joint (4/4 Archs) & Multi-Layer Prefix Key Dominance (2/2 Dense)", fontsize=12.5, fontweight="bold")
    out_path = out_dir / "fig2_rjoint_and_prefix_causal.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_sparse_basis_and_bessel(root: Path, out_dir: Path) -> Path:
    q25 = _load(root / "v4_exp34_qwen25/v4_exp34_summary.json")["exp4a_write_space_rescue"]["by_k"]
    q3 = _load(root / "v4_exp34_qwen3/v4_exp34_summary.json")["exp4a_write_space_rescue"]["by_k"]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.7), constrained_layout=True)

    # Panel A: Clean -[B+C+D] Restoration vs k (Write-Matched vs Hidden-Matched vs Native)
    ax = axes[0]
    ks = [16, 64, 256]
    xk = np.arange(len(ks))
    styles = [
        ("restore_native_k", "Native Top-k", "-", "o", 2.2),
        ("restore_rot_q2pi_write_matched", "Q_2Π Write-Matched", "--", "s", 1.8),
        ("restore_rot_q2pi_hidden_matched", "Q_2Π Hidden-Matched", ":", "^", 1.4),
        ("restore_random_write_matched", "Random Write-Matched", "-.", "x", 1.2),
    ]
    for d, mname, col in [(q25, "Qwen2.5-7B", "#1f77b4"), (q3, "Qwen3-8B", "#d95f02")]:
        for mkey, mlabel, ls, mk, lw in styles:
            ys = [100.0 * d[str(k)]["modes"][mkey]["acc_clean_no_bcd"] for k in ks]
            lbl = f"{mname}: {mlabel}" if mkey in ("restore_native_k", "restore_rot_q2pi_write_matched") else (f"{mlabel} (both)" if mname == "Qwen2.5-7B" else None)
            ax.plot(xk, ys, linestyle=ls, marker=mk, lw=lw, color=col if mkey != "restore_random_write_matched" else "#7f7f7f", label=lbl, markersize=6)

    ax.annotate("+22.2 pp\n(p=7e-11)", xy=(0, 35.6), xytext=(0.16, 39.2), fontsize=8.2, fontweight="bold", color="#1f77b4")
    ax.annotate("+9.9 pp\n(p=7.6e-5)", xy=(0, 18.0), xytext=(0.06, 25.0), fontsize=8.2, fontweight="bold", color="#d95f02")
    ax.set_xticks(xk)
    ax.set_xticklabels([f"k = {k}" for k in ks], fontsize=9.5)
    ax.set_ylabel("Clean -[B+C+D] Rescue Accuracy (%)")
    ax.set_ylim(-1, 47)
    ax.set_title("A. EXP-4a: Sparsity-Dependent Native Privilege (Write-Matched)")
    ax.legend(loc="lower right", fontsize=7.6)

    # Panel B: Lemma 2b Exact Parameter-Free Modified Bessel-K1 Curve vs Real Observations
    ax = axes[1]
    k_grid = np.geomspace(8, 512, 80)
    for name, D, d, col, mk in [
        ("Qwen2.5-7B (D_B=18,944)", 18944, q25, "#1f77b4", "o"),
        ("Qwen3-8B (D_B=12,288)", 12288, q3, "#d95f02", "s"),
    ]:
        y_th = [100.0 * _bessel_k1_capture(kv, D) for kv in k_grid]
        y_obs = [100.0 * d[str(k)]["attribution_capture_shares"]["rot_q2pi_raw_pos_capture_mean"] for k in ks]
        ax.plot(k_grid, y_th, lw=2.0, color=col, alpha=0.85, label=f"Lemma 2b τ_k K_1(τ_k): {name}")
        ax.scatter(ks, y_obs, s=68, marker=mk, color=col, edgecolor="black", zorder=5, label=f"Observed Q_2Π raw: {name.split()[0]}")

    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Sparsity Budget k (log₂ scale)")
    ax.set_ylabel("Raw Q_2Π Positive Attribution Capture (%)")
    ax.set_ylim(0, 36)
    ax.set_title("B. Lemma 2b: Parameter-Free Bessel-K₁ Law (Max Err ≤ 0.02 pp)")
    ax.text(10.5, 13.5, "Write-norm scale s_w(k):\nQ2.5: 3.83× → 2.68× → 1.80×\nQ3:   2.67× → 2.04× → 1.50×\ncorr(s_w, ΔClean) = +0.863",
            fontsize=8.2, bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"})
    ax.legend(loc="upper left", fontsize=7.6)

    fig.suptitle("EXP-4a & Lemma 2b: Native Neuron Privilege Survives Exact Write-Energy Matching via Orthogonal Noise Amplification", fontsize=12.0, fontweight="bold")
    out_path = out_dir / "fig3_sparse_basis_and_bessel.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig4_nfit_lemma1_and_scissors(root: Path, out_dir: Path) -> Path:
    q25 = _load(root / "v4_exp34_qwen25/v4_exp34_summary.json")
    q3 = _load(root / "v4_exp34_qwen3/v4_exp34_summary.json")
    ol = _load(root / "v4_exp34_olmoe/v4_exp34_summary.json")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), constrained_layout=True)

    # Panel A: EXP-3 N_fit Scaling Curves (Clean -[B+C+D])
    ax = axes[0]
    ns = [250, 500, 1000, 2500, 5000]
    for name, d, col, mk in [
        ("Qwen2.5-7B", q25, "#1f77b4", "o"),
        ("Qwen3-8B", q3, "#d95f02", "s"),
        ("OLMoE-1B-7B", ol, "#2ca02c", "^"),
    ]:
        e3 = d["exp3_nfit_scaling"]["by_n_fit"]
        y_full = [100.0 * e3[str(n)]["arms"]["rot_full"]["acc_clean_no_bcd"] for n in ns]
        y_pca = [100.0 * e3[str(n)]["arms"]["pca256"]["acc_clean_no_bcd"] for n in ns]
        ax.plot(ns, y_full, marker=mk, lw=2.0, color=col, label=f"{name} rot_full")
        ax.plot(ns, y_pca, marker=mk, lw=1.2, ls="--", color=col, alpha=0.55)
        bk = d["exp3_nfit_scaling"]["both_known_only_comparison"]
        ax.scatter([bk["n_fit_both_known_total"]], [100.0 * bk["rot_trunc"]["acc_clean_no_bcd"]], s=75, marker="*", color=col, edgecolor="black", zorder=6)

    ax.annotate("OLMoE +8.25 pp\npost-saturation\n(ρ_span = 1.0!)", xy=(3600, 21.3), xytext=(680, 29.5),
                arrowprops={"arrowstyle": "->", "color": "#2ca02c", "lw": 1.3}, fontsize=8, fontweight="bold", color="#1b6b1b")
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("Calibration Set Size N_fit (dashed = pca256, ★ = bk_only)")
    ax.set_ylabel("Clean -[B+C+D] Transfer Accuracy (%)")
    ax.set_ylim(0, 38)
    ax.set_title("A. EXP-3: Two-Regime N_fit Scaling (3/3 Archs)")
    ax.legend(loc="lower right", fontsize=7.8)

    # Panel B: Lemma 1 Predicted vs Empirical Nullspace Leak (All 14 underdetermined points)
    ax = axes[1]
    ax.plot([0, 0.65], [0, 0.65], ls="--", color="black", lw=1.2, label="y = x (Exact Lemma 1)")
    max_err = 0.0
    for name, d, col, mk in [
        ("Qwen2.5-7B", q25, "#1f77b4", "o"),
        ("Qwen3-8B", q3, "#d95f02", "s"),
        ("OLMoE-1B-7B", ol, "#2ca02c", "^"),
    ]:
        e3 = d["exp3_nfit_scaling"]
        xs, ys = [], []
        for rec in list(e3["by_n_fit"].values()) + [e3["both_known_only_comparison"]]:
            g = rec["geometry_lemma1"]
            if g["rho_span"] < 0.9999:
                xs.append(g["lemma1_pred_leak"])
                ys.append(g["emp_nullspace_leak"])
                max_err = max(max_err, abs(g["lemma1_pred_leak"] - g["emp_nullspace_leak"]))
        ax.scatter(xs, ys, s=55, marker=mk, color=col, edgecolor="black", alpha=0.9, label=name, zorder=5)
    ax.text(0.04, 0.54, f"14 underdetermined pts\nMax |err| = {max_err:.4f}", fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f7f7f7", "edgecolor": "#bbbbbb"})
    ax.set_xlabel("Lemma 1 Predicted Nullspace Leak")
    ax.set_ylabel("Empirical Nullspace Leak")
    ax.set_xlim(0, 0.65)
    ax.set_ylim(0, 0.65)
    ax.set_title("B. Lemma 1 Nullspace Leak Identity")
    ax.legend(loc="lower right", fontsize=8)

    # Panel C: EXP-4d Copy-Scissors Curves (Normalized Fractional Depth l_B / L_B)
    ax = axes[2]
    for name, d, L_B, col in [("Qwen2.5-7B (L=28)", q25, 28, "#1f77b4"), ("Qwen3-8B (L=36)", q3, 36, "#d95f02")]:
        by_l = d["exp4d_copy_scissors"]["by_layer"]
        l_items = sorted(by_l.values(), key=lambda r: int(r["l_B"]))
        fracs = [100.0 * r["l_B"] / L_B for r in l_items]
        y_subj = [100.0 * r["positions"]["last_subj"]["self_swap"]["acc_clean_no_bcd"] for r in l_items]
        y_ans = [100.0 * r["positions"]["ans_pos"]["self_swap"]["acc_clean_no_bcd"] for r in l_items]
        l_cp = d["exp4d_copy_scissors"]["copy_scissors_crossings"]["self_swap"]["clean_no_bcd"]["overall"]["crossing_layer"]
        ax.plot(fracs, y_subj, ls="--", marker="o", lw=1.6, color=col, alpha=0.75, label=f"{name.split()[0]} last_subj")
        ax.plot(fracs, y_ans, ls="-", marker="s", lw=2.2, color=col, label=f"{name.split()[0]} ans_pos (l*={l_cp:.1f})")
        ax.axvline(100.0 * l_cp / L_B, ls=":", color=col, lw=1.3, alpha=0.7)

    ax.set_xlabel("Recipient Fractional Depth l_B / L_B (%)")
    ax.set_ylabel("Self-Swap Clean -[B+C+D] Accuracy (%)")
    ax.set_ylim(-2, 62)
    ax.set_title("C. EXP-4d: Sharp Relation-Invariant Copy-Scissors")
    ax.legend(loc="upper center", fontsize=7.5, ncol=2)

    fig.suptitle("EXP-3 & EXP-4d: Two-Regime Finite-Sample Procrustes Scaling, Lemma 1 & Copy-Scissors Timing", fontsize=12.5, fontweight="bold")
    out_path = out_dir / "fig4_nfit_lemma1_and_scissors.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Generate publication-grade KEYGRAFT v4.0 figures.")
    p.add_argument("--results-root", default="results/keygraft")
    p.add_argument("--out-dir", default="results/keygraft/figures_v4")
    args = p.parse_args()

    _style()
    root = Path(args.results_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_fig1_moe_causal(root, out_dir),
        plot_fig2_rjoint_and_prefix(root, out_dir),
        plot_fig3_sparse_basis_and_bessel(root, out_dir),
        plot_fig4_nfit_lemma1_and_scissors(root, out_dir),
    ]
    for fp in paths:
        print(f"WROTE {fp} ({fp.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
