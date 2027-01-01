"""Generate Publication Figure 20 (Phase Xb — Exp 17N):
Controlled 100M-Token From-Scratch Non-Transformer Genesis —
Why Outer-Product State + Short Conv1d Compile the Platonic Operator Without Softmax Attention.

Three publication panels:
  A. Pretraining Bilinear Genesis Trajectory (10M -> 30M -> 100M) across all 4 strictly
     data-identical FineWeb-Edu architectures (mamba2_selective, mamba2_lti_s4,
     mamba2_no_conv1d [-0.37% params], rwkv4_linear_rec [1D state]) with RowShuffle nulls.
  B. Post-Hoc White-Box Triple-Necessity Knockouts on trained mamba2_selective (100M):
     Intact vs -Conv1d vs Conv1d-Only vs -Selectivity vs RowShuffle across C1a, C2, Shuf-P2.
  C. Cross-Paradigm Mid-Stream Stitching Directly into 0-SGD 2 MB Feynman v2 (C1a & C2,
     Model -> Feynman v2 Ridge vs Permuted Null) across all 4 architectures.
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
    p17n = json.loads(
        (repo / "studies/borrowed_geometry/results/exp17n_non_transformer_genesis/summary.json").read_text()
    )
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig20_exp17n_nontf_genesis.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    variants = p17n["variants"]
    var_meta = [
        ("mamba2_selective", "Mamba-2 Selective", "#0D9488", "o", "-"),
        ("mamba2_lti_s4", "Mamba-2 LTI-S4 (Fixed Kernel)", "#2B6CB0", "D", "-"),
        ("mamba2_no_conv1d", "Mamba-2 No-Conv1d (−0.37%)", "#C53030", "s", "--"),
        ("rwkv4_linear_rec", "RWKV-4 Linear Rec (1D State)", "#DD6B20", "^", ":"),
    ]
    present = [m for m in var_meta if m[0] in variants]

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

    fig = plt.figure(figsize=(18.2, 5.7), dpi=300)
    axA = fig.add_axes([0.048, 0.155, 0.285, 0.675])
    axB = fig.add_axes([0.390, 0.155, 0.270, 0.675])
    axC = fig.add_axes([0.718, 0.155, 0.262, 0.675])

    # =====================================================================
    # Panel A: Bilinear C1a Genesis Trajectory (10M -> 30M -> 100M)
    # =====================================================================
    for vkey, lbl, col, mk, ls in present:
        va = variants[vkey]
        traj = va["trajectory"]
        toks = [pt["tokens_m"] for pt in traj]
        ym = [pt["c1a_l64"]["mean"] for pt in traj]
        ys = [pt["c1a_l64"]["std"] for pt in traj]
        ppl = traj[-1]["intact_ppl"]["mean"]
        n_s = va["n_seeds"]
        axA.errorbar(
            toks, ym, yerr=ys, color=col, marker=mk, linestyle=ls, linewidth=1.9,
            markersize=5.8, capsize=2.5,
            label=f"{lbl} (n={n_s}, PPL={ppl:.1f})",
        )

    # Shaded RowShuffle Null reference band from mamba2_selective
    rs_m2 = variants["mamba2_selective"]["rowshuffle_100m"]["c1a_l64"]["mean"]
    axA.axhline(rs_m2, color="#718096", linestyle="-.", linewidth=1.0, alpha=0.8)
    axA.text(12, rs_m2 - 0.032, f"RowShuffle Null ≈ {rs_m2:.2f}", fontsize=6.2, color="#4A5568", style="italic")

    axA.annotate(
        "−0.37% Conv1d or 1D state\nabolishes bilinear Genesis!",
        xy=(100, 0.985), xytext=(55, 0.77),
        fontsize=6.0, fontweight="bold", color="#C53030", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFF5F5", edgecolor="#FEB2B2"),
        arrowprops=dict(arrowstyle="->", color="#C53030", lw=1.0, connectionstyle="arc3,rad=-0.15"),
    )

    axA.set_xlabel("Pretraining Tokens (FineWeb-Edu, Millions)")
    axA.set_ylabel("Held-Out Bilinear C1a MSE (L=64)  [↓ Better]")
    axA.set_xticks([10, 30, 100])
    axA.set_ylim(0.22, 1.12)
    axA.grid(True, linestyle=":", alpha=0.45)
    axA.legend(loc="lower left", fontsize=5.6, frameon=True, facecolor="white", framealpha=0.95)
    axA.set_title("A. From-Scratch Non-Transformer Bilinear Genesis (100M)", pad=10)

    # =====================================================================
    # Panel B: Post-Hoc White-Box Knockouts on Trained Mamba-2 Selective
    # =====================================================================
    m2 = variants["mamba2_selective"]
    t_end = m2["trajectory"][-1]
    rs = m2["rowshuffle_100m"]
    ivs = m2["interventions_100m"]

    conds_b = [
        ("Intact\nMamba-2", "#0D9488", t_end),
        ("−Conv1d\n(Post-Hoc)", "#C53030", ivs.get("no_conv1d", {})),
        ("Conv1d\nOnly", "#DD6B20", ivs.get("conv1d_only", {})),
        ("−Selectivity\n(Fixed Δ)", "#6B46C1", ivs.get("no_selectivity", {})),
        ("RowShuffle\nNull", "#718096", rs),
    ]
    tasks_b = [("c1a_l64", "C1a (Bilinear)"), ("c2_l64", "C2 (Linear LDS)"), ("p2_shuf_l64", "Shuf-P2 (Chaos)")]
    x_b = np.arange(len(tasks_b))
    w_b = 0.16

    for idx, (clbl, col, src) in enumerate(conds_b):
        vals = [src.get(tk, {}).get("mean", np.nan) for tk, _ in tasks_b]
        errs = [src.get(tk, {}).get("std", 0.0) for tk, _ in tasks_b]
        offs = (idx - 2.0) * w_b
        bars = axB.bar(
            x_b + offs, vals, yerr=errs, width=w_b, color=col, alpha=0.90,
            edgecolor="white", capsize=1.6, error_kw=dict(lw=0.75, ecolor="#2D3748"),
            label=clbl.replace("\n", " "),
        )
        for bar, mv, ev in zip(bars, vals, errs):
            if np.isfinite(mv):
                axB.text(
                    bar.get_x() + bar.get_width() / 2.0, min(mv + ev + 0.02, 1.15), f"{mv:.2f}",
                    ha="center", va="bottom", fontsize=5.1, fontweight="bold", color="#1A202C",
                )

    axB.set_xticks(x_b)
    axB.set_xticklabels([t[1] for t in tasks_b], fontsize=7.0)
    axB.set_ylim(0.0, 1.24)
    axB.set_ylabel("Held-Out MSE (L=64)  [↓ Better]")
    axB.grid(True, axis="y", linestyle=":", alpha=0.45)
    axB.legend(loc="upper right", fontsize=5.4, ncol=2, frameon=True, facecolor="white", framealpha=0.95)
    axB.set_title("B. White-Box Triple-Necessity Knockouts (Mamba-2, 100M)", pad=10)

    # =====================================================================
    # Panel C: Cross-Paradigm Mid-Stream Stitch -> 0-SGD 2 MB Feynman v2
    # =====================================================================
    x_c = np.arange(len(present))
    w_c = 0.25
    c1a_m, c1a_e, c1a_z, c1a_ok = [], [], [], []
    c2_m, c2_e, c2_z, c2_ok = [], [], [], []
    null_m = []

    for vkey, _, _, _, _ in present:
        st = variants[vkey]["feynman_v2_stitch_100m"]
        s1 = st.get("c1a", {}).get("model_to_fv2_ridge")
        s2 = st.get("c2", {}).get("model_to_fv2_ridge")
        c1a_m.append(s1["stitched_mse"]["mean"] if s1 else np.nan)
        c1a_e.append(s1["stitched_mse"]["std"] if s1 else 0.0)
        c1a_z.append(s1["perm_z"]["mean"] if s1 else np.nan)
        c1a_ok.append((s1["intact_src_mse"]["mean"] < 0.65) if (s1 and "intact_src_mse" in s1) else True)
        c2_m.append(s2["stitched_mse"]["mean"] if s2 else np.nan)
        c2_e.append(s2["stitched_mse"]["std"] if s2 else 0.0)
        c2_z.append(s2["perm_z"]["mean"] if s2 else np.nan)
        c2_ok.append((s2["intact_src_mse"]["mean"] < 0.65) if (s2 and "intact_src_mse" in s2) else True)
        null_m.append(s1["perm_mean"]["mean"] if s1 else 1.0)

    b1 = axC.bar(x_c - w_c / 2, c1a_m, yerr=c1a_e, width=w_c, color="#0D9488", edgecolor="white", capsize=1.8, label="C1a Stitch (M→Fv2)")
    b2 = axC.bar(x_c + w_c / 2, c2_m, yerr=c2_e, width=w_c, color="#2B6CB0", edgecolor="white", capsize=1.8, label="C2 Stitch (M→Fv2)")
    for bar, ok in zip(b1, c1a_ok):
        if not ok:
            bar.set_facecolor("#CBD5E0")
            bar.set_hatch("///")
            bar.set_edgecolor("#718096")
    for bar, ok in zip(b2, c2_ok):
        if not ok:
            bar.set_facecolor("#E2E8F0")
            bar.set_hatch("///")
            bar.set_edgecolor("#718096")
    axC.axhline(float(np.nanmean(null_m)), color="#718096", linestyle="-.", linewidth=1.0, label="Permuted Null (≈1.00)")

    for bar, mv, ev, zv, ok in zip(b1, c1a_m, c1a_e, c1a_z, c1a_ok):
        if np.isfinite(mv):
            lbl_txt = f"{mv:.2f}\n+{zv:.0f}σ" if (ok and zv >= 0) else (f"{mv:.2f}\n(dead)" if (not ok and mv >= 0.85) else (f"{mv:.2f}\n(skip*)" if not ok else f"{mv:.2f}\n{zv:.0f}σ"))
            axC.text(
                bar.get_x() + bar.get_width() / 2.0, min(mv + ev + 0.015, 1.12), lbl_txt,
                ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="#0F766E" if ok else "#718096",
            )
    for bar, mv, ev, zv, ok in zip(b2, c2_m, c2_e, c2_z, c2_ok):
        if np.isfinite(mv):
            lbl_txt = f"{mv:.2f}\n+{zv:.0f}σ" if (ok and zv >= 0) else (f"{mv:.2f}\n(dead)" if (not ok and mv >= 0.85) else (f"{mv:.2f}\n(skip*)" if not ok else f"{mv:.2f}\n{zv:.0f}σ"))
            axC.text(
                bar.get_x() + bar.get_width() / 2.0, min(mv + ev + 0.015, 1.12), lbl_txt,
                ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="#1E4E8C" if ok else "#718096",
            )
    axC.text(
        0.98, 0.96, "*Hatched: dead parent\n(intact src > 0.65;\nskip-only passthrough)",
        transform=axC.transAxes, ha="right", va="top", fontsize=5.2, style="italic", color="#4A5568",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F7FAFC", edgecolor="#CBD5E0"),
    )

    short_names = {
        "mamba2_selective": "Mamba-2\nSelective",
        "mamba2_lti_s4": "Mamba-2\nLTI-S4",
        "mamba2_no_conv1d": "Mamba-2\nNo-Conv1d",
        "rwkv4_linear_rec": "RWKV-4\n(1D State)",
    }
    axC.set_xticks(x_c)
    axC.set_xticklabels([short_names[m[0]] for m in present], fontsize=6.8)
    axC.set_ylim(0.0, 1.24)
    axC.set_ylabel("Stitched Held-Out MSE  [↓ Better]")
    axC.grid(True, axis="y", linestyle=":", alpha=0.45)
    axC.legend(loc="upper left", fontsize=5.5, frameon=True, facecolor="white", framealpha=0.95)
    axC.set_title("C. Zero-Attention → 0-SGD Feynman v2 Mid-Stream Stitch", pad=10)

    fig.suptitle(
        "Phase Xb (Exp 17N): Confound-Free 100M-Token Non-Transformer Genesis — Outer-Product State + Short Conv1d Compile the Platonic Operator Without Softmax",
        fontsize=10.0, fontweight="bold", y=0.975,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Publication Figure 20 -> {out_path}")


if __name__ == "__main__":
    main()
