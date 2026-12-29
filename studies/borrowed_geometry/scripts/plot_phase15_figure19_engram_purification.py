"""Generate Publication Figure 19 (Phase XV — Exp 17S, Complete 8-Arm Causal Dissection):
Position-Wise Layer-2 ROM Purification & 6-Layer Free Effective Depth vs.
Cross-Token Engram Short-Circuit (100M FineWeb-Edu, 12L d=512 RoPE, n=2 Seeds: 42, 101).

Three publication panels:
  A. Complete 8-Arm Depth-Inversion Matrix (Bare 0%-MLP / 0%-Engram C1a MSE across
     L0..L3, L0..L5, L6..L11, and Full L0..L11): shows mirror-image 6-layer depth
     inversion ONLY under strictly position-wise Layer-2 ROM (no Conv1d, no N-gram),
     zero shift from untying L0 embeddings, and collapse under cross-token bypasses.
  B. Outer BPE Shell Evacuation (-L0..2 MLPs deletion PPL on log scale) annotated with
     100M intact LM PPL across all 8 arms (34.1x drop under gated position-wise L2 ROM).
  C. Why Position-Wise + Context-Gated Wins Every Physics Axis (L0..3 C2, Anisotropic
     kappa=100, High-Dim d=16, and Analytical 1 - cos(J, Exact RLS)): isolates Conv1d
     short-circuiting, static L2 d=16 interference, and alpha_t=0.254 gate rescue.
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
    p17s = json.loads(
        (repo / "studies/borrowed_geometry/results/exp17s_engram_purification/summary.json").read_text()
    )
    out_path = repo / "studies/borrowed_geometry/results/phase5_figures/fig19_exp17s_engram_purification.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arms = p17s["arms"]
    arm_rows = [
        ("dense_baseline", "Dense RoPE Baseline", "#2B6CB0"),
        ("untied_baseline", "Untied L0 Embed (Control)", "#4A5568"),
        ("unigram_L2_noconv", "L2 Unigram (No-Conv, +Gate)", "#0D9488"),
        ("unigram_L2_nogate_noconv", "L2 Unigram (No-Conv, Static)", "#38A169"),
        ("engram_L2_noconv", "L2 2+3-gram (No-Conv, +Gate)", "#B7791F"),
        ("engram_L2_unigram_null", "L2 Unigram (+Conv1d, +Gate)", "#DD6B20"),
        ("engram_L2", "DeepSeek Engram L2 (+Conv)", "#C53030"),
        ("engram_L2_L6", "Dual Engram L2+L6 (+Conv)", "#6B46C1"),
    ]
    present = [r for r in arm_rows if r[0] in arms]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.titlesize": 9.1,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.9,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(18.6, 6.2), dpi=300)
    axA = fig.add_axes([0.145, 0.140, 0.255, 0.695])
    axB = fig.add_axes([0.455, 0.140, 0.215, 0.695])
    axC = fig.add_axes([0.725, 0.140, 0.258, 0.695])

    # =====================================================================
    # Panel A: 8-Arm Depth-Inversion Matrix (Bare 0%-MLP C1a MSE)
    # =====================================================================
    slices = [
        ("early_L0_L3", "Early\nL0..L3"),
        ("first_half_L0_L5", "1st Half\nL0..L5"),
        ("second_half_L6_L11", "2nd Half\nL6..L11"),
        ("full_L0_L11", "Full\nL0..L11"),
    ]
    mat = np.zeros((len(present), len(slices)), dtype=np.float64)
    mat_std = np.zeros_like(mat)
    for ri, (akey, _, _) in enumerate(present):
        dp = arms[akey]["depth_profile_100m"]
        for ci, (skey, _) in enumerate(slices):
            mat[ri, ci] = dp[skey]["c1a_l64"]["mean"]
            mat_std[ri, ci] = dp[skey]["c1a_l64"]["std"]

    im = axA.imshow(mat, cmap="RdYlGn_r", vmin=0.14, vmax=0.98, aspect="auto")
    for ri in range(len(present)):
        for ci in range(len(slices)):
            v = mat[ri, ci]
            s = mat_std[ri, ci]
            txt_col = "white" if (v < 0.30 or v > 0.88) else "#1A202C"
            lbl = f"{v:.2f}\n±{s:.2f}" if s >= 0.005 else f"{v:.2f}"
            axA.text(ci, ri, lbl, ha="center", va="center", fontsize=6.4, fontweight="bold", color=txt_col)

    # Highlight the 2 strictly position-wise L2 ROM rows (6-layer depth inversion!)
    pos_idxs = [i for i, r in enumerate(present) if r[0] in ("unigram_L2_noconv", "unigram_L2_nogate_noconv")]
    if pos_idxs:
        y0, y1 = min(pos_idxs) - 0.5, max(pos_idxs) + 0.5
        rect = plt.Rectangle((-0.48, y0), len(slices) - 0.04, y1 - y0, fill=False, edgecolor="#0D9488", linewidth=2.2, zorder=5)
        axA.add_patch(rect)

    axA.set_xticks(range(len(slices)))
    axA.set_xticklabels([s[1] for s in slices], fontsize=7.0, fontweight="bold")
    axA.set_yticks(range(len(present)))
    axA.set_yticklabels([r[1] for r in present], fontsize=7.1, fontweight="bold")
    for tick, (_, _, col) in zip(axA.get_yticklabels(), present):
        tick.set_color(col)
    axA.spines["top"].set_visible(False)
    axA.spines["right"].set_visible(False)
    axA.set_title("A. 6-Layer Depth Inversion (Bare 0%-MLP C1a MSE ↓)", pad=10)
    cbar = fig.colorbar(im, ax=axA, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=6.5)
    cbar.set_label("C1a MSE [↓ Alive]", fontsize=6.8)

    # =====================================================================
    # Panel B: Outer BPE Shell Offload (-L0..2 MLPs PPL, Log Scale) + Intact PPL
    # =====================================================================
    y_b = np.arange(len(present))
    ppls_del = [arms[r[0]]["trajectory"][-1]["no_early_mlp_ppl"]["mean"] for r in present]
    ppls_int = [arms[r[0]]["trajectory"][-1]["intact_ppl"]["mean"] for r in present]
    cols_b = [r[2] for r in present]

    bars_b = axB.barh(y_b, ppls_del, height=0.66, color=cols_b, alpha=0.88, edgecolor="white")
    axB.set_xscale("log")
    axB.set_xlim(35, 16000)
    axB.set_yticks(y_b)
    axB.set_yticklabels(["" for _ in present])
    axB.invert_yaxis()
    axB.grid(True, axis="x", linestyle=":", alpha=0.45)

    base_del = arms["dense_baseline"]["trajectory"][-1]["no_early_mlp_ppl"]["mean"]
    for bar, pv, ip, (akey, _, col) in zip(bars_b, ppls_del, ppls_int, present):
        ratio = base_del / max(pv, 1e-6)
        r_str = f" ({ratio:.0f}×↓)" if ratio >= 3.0 else ""
        tag = f" {pv:.0f}{r_str}  [PPL {ip:.2f}]"
        axB.text(
            pv * 1.08, bar.get_y() + bar.get_height() / 2.0, tag,
            va="center", ha="left", fontsize=5.8, fontweight="bold" if akey == "unigram_L2_noconv" else "normal",
            color="#0F766E" if akey == "unigram_L2_noconv" else "#1A202C",
        )

    axB.set_xlabel("Val PPL Deleting L0..L2 MLPs (Log Scale)  [↓ More Offloaded]")
    axB.set_title("B. Outer BPE Shell Evacuation & Intact PPL", pad=10)

    # =====================================================================
    # Panel C: Key Mechanistic Prototypes Across 4 Physics Axes
    # =====================================================================
    proto_keys = [
        ("dense_baseline", "Dense RoPE", "#2B6CB0"),
        ("untied_baseline", "Untied L0", "#4A5568"),
        ("unigram_L2_nogate_noconv", "L2 Unigram (Static)", "#38A169"),
        ("unigram_L2_noconv", "L2 Unigram (+Gate)", "#0D9488"),
        ("engram_L2", "DeepSeek Engram L2", "#C53030"),
    ]
    proto_present = [p for p in proto_keys if p[0] in arms]
    metrics_c = [
        ("Early Shift\nL0..L3 C2 ↓", lambda a: (a["depth_profile_100m"]["early_L0_L3"]["c2_l64"]["mean"], a["depth_profile_100m"]["early_L0_L3"]["c2_l64"]["std"])),
        ("Anisotropic\nκ=100 C1a ↓", lambda a: (a["operator_17o_100m"]["k100"]["mean"], a["operator_17o_100m"]["k100"]["std"])),
        ("High-Dim\nd=16 C1a ↓", lambda a: (a["operator_17o_100m"]["d16_l64"]["mean"], a["operator_17o_100m"]["d16_l64"]["std"])),
        ("Exact RLS\ncos(J, RLS) ↑", lambda a: (a["operator_17o_100m"]["cos_rls"]["mean"], a["operator_17o_100m"]["cos_rls"]["std"])),
    ]
    x_c = np.arange(len(metrics_c))
    w_c = 0.155

    for idx, (akey, lbl, col) in enumerate(proto_present):
        a = arms[akey]
        vals = [fn(a)[0] for _, fn in metrics_c]
        errs = [fn(a)[1] for _, fn in metrics_c]
        offs = (idx - (len(proto_present) - 1) / 2.0) * w_c
        bars = axC.bar(
            x_c + offs, vals, yerr=errs, width=w_c, color=col, alpha=0.92,
            edgecolor="white", capsize=1.6, error_kw=dict(lw=0.75, ecolor="#2D3748"), label=lbl,
        )
        for bar, mv, ev in zip(bars, vals, errs):
            axC.text(
                bar.get_x() + bar.get_width() / 2.0, min(mv + ev + 0.018, 1.15), f"{mv:.2f}",
                ha="center", va="bottom", fontsize=5.0, fontweight="bold", color="#1A202C",
            )

    axC.annotate(
        "Gate α≈0.25 rescues\nd=16 (−37%) & κ=100!",
        xy=(2.0 + 0.5 * w_c, 0.64), xytext=(2.82, 1.10),
        fontsize=5.8, fontweight="bold", color="#0D9488", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#E6FFFA", edgecolor="#81E6D9"),
        arrowprops=dict(arrowstyle="->", color="#0D9488", lw=1.0, connectionstyle="arc3,rad=0.12"),
    )

    axC.set_xticks(x_c)
    axC.set_xticklabels([m[0] for m in metrics_c], fontsize=6.7)
    axC.set_ylim(0.0, 1.28)
    axC.set_ylabel("Bare 0%-MLP Held-Out MSE (Cols 1–3 ↓) / Cosine (Col 4 ↑)")
    axC.grid(True, axis="y", linestyle=":", alpha=0.45)
    axC.legend(loc="upper left", fontsize=5.4, frameon=True, facecolor="white", framealpha=0.95)
    axC.set_title("C. Mechanism Isolation: Gate Rescue vs. Conv1d Short-Circuit", pad=10)

    fig.suptitle(
        "Phase XV (Exp 17S, 8-Arm Causal Dissection, n=2): Strictly Position-Wise Layer-2 ROM Unlocks 6-Layer Free Effective Depth & Purifies 0%-MLP Attention, While Cross-Token Engram Short-Circuits It",
        fontsize=9.6, fontweight="bold", y=0.975,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Publication Figure 19 -> {out_path}")


if __name__ == "__main__":
    main()
