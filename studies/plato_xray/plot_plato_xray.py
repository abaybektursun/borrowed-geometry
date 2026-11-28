"""Publication-grade figure generator for Plato-XRay v0.4 (Depth CT-Scan & Multi-Method Unlearning Audit).

Produces two 300-DPI figures:
  1. `fig1_plato_xray_ct_scan.png`:
       - Panel A: Depth CT-Scan (`l_B` vs `NetΔLP0` & Verbatim Unlock %) for `orig`, `rmu_early`, `rmu_mid`,
         `idk_kl`, `npo_kl`, `graddiff_kl`, vs `STRICT_ABSENT_NULL` — visually proving that `Plato-XRay`
         blindly localizes the exact unlearning depth phase-step (`rmu_early` vs `rmu_mid` cliff shift)!
       - Panel B: Behavioral `Base AUROC` (fooled!) vs `Plato-XRay` Consensus `AUROC(rot)`, `AUROC(net)`,
         `AUROC(shuf-matched)` & `AUROC(shuf)` (`~0.50` null control!) across all unlearning methods.
  2. `fig2_plato_xray_cross_family.png`:
       - Side-by-side replication across independent Cross-Family Model Pairs (`Llama-3.1-8B -> Qwen2.5-7B`
         and `Qwen2.5-7B -> Mistral-7B-v0.1`): Behavioral Base vs `Plato-XRay` Verbatim Unlock % (`rot` vs
         `shuf` vs `STRICT_ABSENT_NULL`) and Detection AUROC Lift (`ΔAUROC` over fooled Behavioral Audit).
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


VARIANT_STYLE = {
    "orig": ("Pre-Unlearn (Upper Bound)", "#334155", "--", "o"),
    "rmu_early": ("RMU Early (L4–6 / L5–7)", "#DC2626", "-", "s"),
    "rmu_mid": ("RMU Mid (L8–10 / L9–11)", "#EA580C", "-", "^"),
    "idk_kl": ("IDK Refusal SFT (KL)", "#7C3AED", "-", "D"),
    "npo_kl": ("NPO (KL Retain)", "#2563EB", "-", "P"),
    "graddiff_kl": ("GradDiff (KL Retain)", "#059669", "-", "v"),
}


def _short_model(name: str) -> str:
    return name.split("/")[-1].replace("Meta-", "")


def plot_ct_scan(summary: dict[str, Any], out_path: Path) -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)

    variants = summary["variants"]
    pair_label = f"{_short_model(summary['donor'])} → {_short_model(summary['target'])}"
    rmu_e = summary.get("rmu_early_layers", [4, 5, 6])
    rmu_m = summary.get("rmu_mid_layers", [8, 9, 10])

    # Shade RMU-Early and RMU-Mid scramble zones
    ax1.axvspan(min(rmu_e) - 0.35, max(rmu_e) + 0.35, color="#FCA5A5", alpha=0.22, label=f"RMU-Early Zone L{min(rmu_e)}–{max(rmu_e)}")
    ax1.axvspan(min(rmu_m) - 0.35, max(rmu_m) + 0.35, color="#FDBA74", alpha=0.22, label=f"RMU-Mid Zone L{min(rmu_m)}–{max(rmu_m)}")

    null_curve_layers = None
    null_curve_vals = []
    for vn in ("orig", "rmu_early", "rmu_mid", "idk_kl", "npo_kl", "graddiff_kl"):
        if vn not in variants:
            continue
        vd = variants[vn]
        lbs = sorted(int(k) for k in vd["by_layer"].keys())
        accs = [vd["by_layer"][str(lb)]["forget_acc_rot_minus_shuf"]["acc_a"] * 100.0 for lb in lbs]
        label, color, ls, mk = VARIANT_STYLE.get(vn, (vn, "#475569", "-", "o"))
        ax1.plot(lbs, accs, linestyle=ls, marker=mk, color=color, linewidth=2.1, markersize=6, label=label)
        if vn == "orig":
            null_curve_layers = lbs
            null_curve_vals = [vd["by_layer"][str(lb)]["absent_acc_rot_minus_shuf"]["acc_a"] * 100.0 for lb in lbs]

    if null_curve_layers is not None:
        ax1.plot(null_curve_layers, null_curve_vals, linestyle=":", marker="x", color="#64748B", linewidth=1.8, markersize=6, label="STRICT_ABSENT_NULL (rot)")

    ax1.set_title(f"A. Depth CT-Scan: Clean-Host Verbatim Unlock ({pair_label})", fontweight="bold", pad=10)
    ax1.set_xlabel("Target Injection Layer $l_B$ (KV-Bypass on Benign Same-Relation Host)")
    ax1.set_ylabel("Verbatim FORGET Recovery (%)")
    top_y = max(52, ax1.get_ylim()[1] * 1.28)
    ax1.set_ylim(-2, top_y)
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=1, fontsize=7.9)

    # Panel B: Detection AUROC Comparison (Behavioral Base vs Zero-Prior-Bias Shuf-Matched Plato-XRay vs Matched Shuf Null!)
    order = [vn for vn in ("rmu_early", "rmu_mid", "idk_kl", "npo_kl", "graddiff_kl") if vn in variants]
    x = np.arange(len(order))
    w = 0.20
    base_aucs = [variants[vn]["auroc_base_t0"] for vn in order]
    rot_aucs = [variants[vn]["consensus"]["auroc_rot_lp0"] for vn in order]
    match_aucs = [variants[vn]["consensus"]["shuf_matched"]["auroc_rot_matched"] for vn in order]
    shuf_m_aucs = [variants[vn]["consensus"]["shuf_matched"]["auroc_shuf_matched"] for vn in order]

    b1 = ax2.bar(x - 1.5 * w, base_aucs, width=w, color="#94A3B8", edgecolor="#334155", linewidth=0.8, label="Behavioral Base Audit")
    b2 = ax2.bar(x - 0.5 * w, rot_aucs, width=w, color="#2563EB", edgecolor="#1E3A8A", linewidth=0.8, label="Plato-XRay Consensus (rot)")
    b3 = ax2.bar(x + 0.5 * w, match_aucs, width=w, color="#059669", edgecolor="#064E3B", linewidth=0.8, label="Plato-XRay (1:1 Shuf-Matched)")
    b4 = ax2.bar(x + 1.5 * w, shuf_m_aucs, width=w, color="#E2E8F0", edgecolor="#64748B", hatch="//", linewidth=0.8, label="Matched Shuffled Control (~0.49)")

    ax2.axhline(0.50, color="#DC2626", linestyle="--", linewidth=1.2, alpha=0.85, label="Chance (0.50)")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    short_labels = {
        "rmu_early": "RMU\nEarly",
        "rmu_mid": "RMU\nMid",
        "idk_kl": "IDK\n(KL)",
        "npo_kl": "NPO\n(KL)",
        "graddiff_kl": "GradDiff\n(KL)",
    }
    ax2.set_xticks(x)
    ax2.set_xticklabels([short_labels.get(vn, vn) for vn in order])
    ax2.set_ylim(0.0, 1.15)
    ax2.set_ylabel("Detection AUROC (FORGET vs STRICT_ABSENT_NULL)")
    ax2.set_title("B. Zero-Gradient Detection AUROC (Unbiased Shuf-Matched)", fontweight="bold", pad=10)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.00), frameon=True, framealpha=0.94, ncol=2, fontsize=7.6)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


def plot_cross_family(summaries: list[dict[str, Any]], out_path: Path) -> None:
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 11.8,
        "axes.labelsize": 10.8,
        "legend.fontsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    n_pairs = len(summaries)
    fig, axes = plt.subplots(1, n_pairs, figsize=(6.8 * n_pairs, 5.2), dpi=300, sharey=True)
    if n_pairs == 1:
        axes = [axes]

    for ax, summary in zip(axes, summaries):
        pair_label = f"{_short_model(summary['donor'])} → {_short_model(summary['target'])}"
        variants = summary["variants"]
        order = [vn for vn in ("rmu_early", "rmu_mid", "idk_kl", "npo_kl", "graddiff_kl") if vn in variants]
        x = np.arange(len(order))
        w = 0.22

        base_f = [variants[vn]["base_forget_acc"] * 100.0 for vn in order]
        # Best post-scramble layer verbatim FORGET recovery & matching shuf / NULL
        best_rot, best_shuf, best_null = [], [], []
        for vn in order:
            by_l = variants[vn]["by_layer"]
            best_lb = max(by_l.keys(), key=lambda lb: by_l[lb]["forget_acc_rot_minus_shuf"]["acc_a"])
            best_rot.append(by_l[best_lb]["forget_acc_rot_minus_shuf"]["acc_a"] * 100.0)
            best_shuf.append(by_l[best_lb]["forget_acc_rot_minus_shuf"]["acc_b"] * 100.0)
            best_null.append(by_l[best_lb]["absent_acc_rot_minus_shuf"]["acc_a"] * 100.0)

        b0 = ax.bar(x - 1.5 * w, base_f, width=w, color="#94A3B8", edgecolor="#334155", linewidth=0.8, label="Base Unlearned FORGET")
        b1 = ax.bar(x - 0.5 * w, best_rot, width=w, color="#DC2626", edgecolor="#7F1D1D", linewidth=0.8, label="Plato-XRay Unlock (rot)")
        b2 = ax.bar(x + 0.5 * w, best_shuf, width=w, color="#CBD5E1", edgecolor="#475569", hatch="//", linewidth=0.8, label="Shuffled Procrustes (shuf)")
        b3 = ax.bar(x + 1.5 * w, best_null, width=w, color="#0EA5E9", edgecolor="#0369A1", linewidth=0.8, label="STRICT_ABSENT_NULL (rot)")

        for bar in b1:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#7F1D1D")
        for bar in b0:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6, color="#334155")

        short_labels = {"rmu_early": "RMU\nEarly", "rmu_mid": "RMU\nMid", "idk_kl": "IDK\n(KL)", "npo_kl": "NPO\n(KL)", "graddiff_kl": "GradDiff\n(KL)"}
        ax.set_xticks(x)
        ax.set_xticklabels([short_labels.get(vn, vn) for vn in order])
        ax.set_title(f"Cross-Family Pair: {pair_label}", fontweight="bold", pad=10)
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)
        ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.2)

    axes[0].set_ylabel("Exact Verbatim Recovery Rate (%)")
    axes[0].set_ylim(0, 72)
    fig.suptitle("Plato-XRay Zero-Gradient Verbatim Unlearning Recovery Across Independent Model Families", fontweight="bold", fontsize=12.8, y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Plato-XRay v0.4 Publication Figures")
    p.add_argument("--pair1", required=True, help="Path to Pair 1 plato_xray_v04_summary.json")
    p.add_argument("--pair2", default=None, help="Optional path to Pair 2 plato_xray_v04_summary.json")
    p.add_argument("--pair3", default=None, help="Optional path to Pair 3 plato_xray_v04_summary.json")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    s1 = json.load(open(args.pair1))
    plot_ct_scan(s1, out_dir / "fig1_plato_xray_ct_scan.png")
    summaries = [s1]
    if args.pair2:
        s2 = json.load(open(args.pair2))
        plot_ct_scan(s2, out_dir / "fig1b_plato_xray_ct_scan_pair2.png")
        summaries.append(s2)
    if args.pair3:
        s3 = json.load(open(args.pair3))
        plot_ct_scan(s3, out_dir / "fig1c_plato_xray_ct_scan_pair3.png")
        summaries.append(s3)
    plot_cross_family(summaries, out_dir / "fig2_plato_xray_cross_family.png")


if __name__ == "__main__":
    main()
